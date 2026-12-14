import argparse
import csv
import os
import pickle
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import random
import time
from logging import getLogger

import numpy as np
import torch

from src.datasets import CharDataset, InfiniteDataLoader, load_initial_data, update_datasets
from src.envs import ENVS, build_env
from src.envs.environment import do_stats
from src.evaluator import sample_and_score_NN, sample_and_score_rnd_flip
from src.models.model import Transformer
from src.trainer import reload_model_optimizer, train
from src.utils import bool_flag, force_release_memory, initialize_exp, load_run_state, log_resources, save_run_state, write_important_metrics

logger = getLogger()

# Single file holding the whole state of the run at the end of an epoch.
# It is written atomically, so it is always consistent: model, optimizer, datasets,
# counters and RNG states all refer to the same epoch boundary.
CHECKPOINT_FILE = "checkpoint.pt"
# saved in the checkpoint and restored on resume, like the seed
RANDOM_FLIP_PARAMS = ("model_ratio", "flip_ratio", "edges_ratio", "flip_prob")


def get_rng_states(device):
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device == "cuda":
        states["cuda"] = torch.cuda.get_rng_state_all()
    elif device == "mps":
        states["mps"] = torch.mps.get_rng_state()
    return states


def set_rng_states(states, device):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if device == "cuda" and "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])
    elif device == "mps" and "mps" in states:
        torch.mps.set_rng_state(states["mps"])


def save_checkpoint(dump_path, state):
    # write to a temporary file and rename it: a crash during the save never corrupts the checkpoint
    path = os.path.join(dump_path, CHECKPOINT_FILE)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(dump_path):
    path = os.path.join(dump_path, CHECKPOINT_FILE)
    if not os.path.isfile(path):
        return None
    # map_location="cpu": RNG states must be CPU ByteTensors; model/optimizer
    # tensors are moved to the right device by load_state_dict.
    # weights_only=False: the checkpoint contains datasets (custom classes) and the numpy RNG state.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    logger.info(f"resuming from {path} (epoch {ckpt['n_epoch']})")
    return ckpt


def last_logged_epoch(metric_file):
    if not os.path.isfile(metric_file) or os.path.getsize(metric_file) == 0:
        return None
    with open(metric_file, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    return int(rows[-1]["epoch"]) if rows else None


def get_parser():
    parser = argparse.ArgumentParser("A simple Axplorer loop for different maths problems")

    parser.add_argument("--gensize", type=int, default=100000, help="Number of generate initial values")
    parser.add_argument("--max_epochs", type=int, default=2000, help="Number of epochs")
    parser.add_argument("--max_steps", type=int, default=50000, help="number of training steps.")
    parser.add_argument("--num_samples_from_model", type=int, default=500000, help="sample the specified number from the model in each loop")
    parser.add_argument("--pop_size", type=int, default=200000, help="Total maximum number of examples at each epoch")
    parser.add_argument("--ntest", type=int, default=1000, help="Size of test set")
    parser.add_argument("--env_name", type=str, default="square", help="Math problem to be addressed")
    ENVS[parser.parse_known_args()[0].env_name].register_args(parser)

    parser.add_argument("--process_pool", type=bool_flag, default="true", help="use process_pool to generate and score initial data")
    parser.add_argument("--always_search", type=bool_flag, default="true", help="if True, use local search for all examples generated")
    parser.add_argument("--redeem_only", type=bool_flag, default="false", help="if True, save invalid examples only")
    parser.add_argument("--new_proportion", type=float, default=0.0, help="proportion of new samples in test set")

    parser.add_argument("--num_workers", type=int, default=8, help="number of data workers for both train/test")
    parser.add_argument("--num_eval_steps", type=int, default=500, help="number of step between each evaluation during training.")
    parser.add_argument("--seed", type=int, default=-1, help="seed")
    # sampling
    parser.add_argument("--top_k", type=int, default=-1, help="top-k for sampling, -1 means no top-k")
    # model
    parser.add_argument("--n_layer", type=int, default=4, help="number of layers")
    parser.add_argument("--n_head", type=int, default=8, help="number of heads (in a transformer)")
    parser.add_argument("--n_embd", type=int, default=256, help="number of feature channels in the model")
    parser.add_argument("--no_positional", type=bool_flag, default="false", help="no positional embedding")
    parser.add_argument("--max_len", type=int, default=500, help="Block size, maximum length of sequences")
    parser.add_argument("--model_ratio", type=float, default=1.0, help="percentage of graphs modified after local search")
    # if modified_percentage = 0, the graphs are generated only with local_search steps
    
    # random flip
    # OSS flip_ratio + model_ratio < = 1.0
    # model only if model_ratio = 1, flip_ratio = 0
    # random flip only if model_ratio = 0, flip_ratio = 1
    # I don't think it makes sense to use both, so I will not implement it
    # local search only if model_ratio = 0, flip_ratio = 0
    parser.add_argument("--flip_ratio", type=float, default=0.0, help="percentage of graphs modified with random flip")
    parser.add_argument("--edges_ratio", type=float, default=0.0, help="ratio of random-flipped edges for each training point")
    parser.add_argument("--flip_prob", type=float, default=0.5, help="probability of an edge being flipped for each training point")
    # optimization
    parser.add_argument("--batch_size", type=int, default=32, help="batch size during optimization")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")
    # evaluation against known "good sequences"
    # cambiando gen_batch_size il numero di campioni resta lo stesso e cambia solo l'esecuzione:
        # Più grande: usi meglio la GPU, ma serve più memoria (il tensore è gen_batch_size × max_len) e i task CPU di decodifica e punteggio sono più grossi e meno numerosi.
        # Più piccolo: usi meno memoria, ma fai più chiamate e hai più overhead.
    # Attenzione: se num_samples_from_model non è un multiplo di gen_batch_size, il resto viene scartato.
    parser.add_argument("--gen_batch_size", type=int, default=1000, help="generation batch size")
    parser.add_argument("--temperature", type=float, default=1.0, help="temperature")
    parser.add_argument("--temp_span", type=int, default=0, help="temperature span")
    parser.add_argument("--inc_temp", type=float, default=0.0, help="temperature")
    parser.add_argument("--keep_only_unique", type=bool_flag, default="true", help="keep only unique data")
    parser.add_argument("--save_best", type=bool_flag, default="false", help="save best model based on test loss")

    # path and ports
    parser.add_argument("--dump_path", type=str, default="checkpoint", help="Experiment dump path")
    parser.add_argument("--command", type=int, default=1, help="Command 1 to allow writing on metrics.csv")
    parser.add_argument("--exp_name", type=str, default="debug", help="Experiment name")
    parser.add_argument("--exp_id", type=str, default="", help="Experiment ID")
    parser.add_argument("--cpu", type=bool_flag, default="false", help="run on cpu only")
    parser.add_argument("--data_generation_only", type=bool_flag, default="false", help="only generate data and exit")

    return parser


if __name__ == "__main__":
    print("Starting training script")
    parser = get_parser()
    args = parser.parse_args()
    # Undirected graphs only
    n_edges = args.N * (args.N - 1) // 2

    # model and random flip are alternatives, not mixed: only (model_ratio, flip_ratio) = (1, 0) or (0, 1)
    if (args.model_ratio, args.flip_ratio) not in [(1.0, 0.0), (0.0, 1.0)]:
        parser.error(
            f"--model_ratio {args.model_ratio} --flip_ratio {args.flip_ratio} not supported: "
            "use --model_ratio 1 --flip_ratio 0 (model) or --model_ratio 0 --flip_ratio 1 (random flip)"
        )

    if args.exp_id == "" and os.environ.get("MODAL_EXP_ID") is None:
        os.environ["MODAL_EXP_ID"] = time.strftime("%Y_%m_%d_%H_%M_%S")
        args.exp_id = os.environ["MODAL_EXP_ID"]

    if args.cpu:
        args.device = "cpu"
    elif torch.cuda.is_available():
        args.device = "cuda"
    elif torch.backends.mps.is_available():
        args.device = "mps"
    else:
        args.device = "cpu"
        print("No GPU available (CUDA/MPS): falling back to CPU.")

    fused = True if args.device in ["cuda", "mps"] else False

    logger = initialize_exp(args)
    if not os.path.exists(args.dump_path):
        os.makedirs(args.dump_path)

    # full state of a previous run of this experiment (same dump_path / exp_id), if any
    ckpt = load_checkpoint(args.dump_path)

    if ckpt is not None:
        if args.seed >= 0 and args.seed != ckpt["seed"]:
            logger.warning(f"--seed {args.seed} ignored: resuming the run started with seed {ckpt['seed']}")
        args.seed = ckpt["seed"]
        # same for the random flip parameters: a resumed run keeps the configuration it was started with
        # (checkpoints written before these were saved have no "random_flip" key: keep the command line values)
        for name, value in ckpt.get("random_flip", {}).items():
            if getattr(args, name) != value:
                logger.warning(f"--{name} {getattr(args, name)} ignored: resuming the run started with {name}={value}")
            setattr(args, name, value)
    elif args.seed < 0:
        args.seed = np.random.randint(1_000_000_000)
    logger.info(f"seed: {args.seed}")
    print(f"Starting with seed: {args.seed}")

    # dumped only now, with the values actually used: drawn seed, parameters restored from the checkpoint
    with open(os.path.join(args.dump_path, "params.pkl"), "wb") as f:
        pickle.dump(args, f)

    # seed every generator once the seed is known (torch.manual_seed also seeds cuda).
    # On a resume these states are overwritten below with the ones saved in the checkpoint.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "mps":
        torch.mps.manual_seed(args.seed)

    env = build_env(args)
    exists_optimum = env.exists_optimum
    # counters of the whole run: reloaded from the checkpoint (or the legacy run_state.json) when a run is restarted
    # always defined, so the final log works also when no optimum is known
    if ckpt is not None:
        run_state = ckpt["run_state"]
    else:
        run_state = load_run_state(
            args.dump_path, {"optimum_counter": 0, "first_found": False, "first_found_epoch": None, "n_local_searches": 0, "best_loss": None}
        )
    optimum_counter = run_state["optimum_counter"]
    first_found = run_state["first_found"]
    first_found_epoch = run_state["first_found_epoch"]

    classname = env.data_class

    try:
        args.vocab_size = len(env.tokenizer.itos)

        args.block_size = args.max_len + 2
        stoi = env.tokenizer.stoi
        itos = env.tokenizer.itos

        # Initialize transformer
        # if model_ratio = 0, the model is still used to generate the first batch
        model = Transformer(args, stoi["PAD"], stoi["EOS"])
        model.to(args.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.99), eps=1e-8, fused=fused
        )
        if ckpt is not None:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            # legacy restart (runs started before checkpoint.pt existed)
            reload_model_optimizer(args, model, optimizer)

        train_data_path = os.path.join(args.dump_path, "train_data.pkl")
        test_data_path = os.path.join(args.dump_path, "test_data.pkl")
        if ckpt is not None:
            train_set, test_set = ckpt["train_set"], ckpt["test_set"]
        else:
            print(f"Loading initial data for {classname}")
            train_set, test_set = load_initial_data(args, classname)
        if args.data_generation_only:
            logger.info("Data generation only mode. Exiting...")
            exit(0)

        # transformer (--model_ratio 1) or random flip (--flip_ratio 1): checked at the start of main
        use_random_flip = args.flip_ratio == 1
        if use_random_flip:
            # the model is built anyway (it is saved in the checkpoint) but never trained nor sampled:
            # at every epoch all the graphs of train_set are flipped + local search, and the result
            # becomes the new train_set (epoch 0: the initial train set)
            logger.info(f"Using random flip only, no model training (edges_ratio={args.edges_ratio}, flip_prob={args.flip_prob})")

        # log initial stats
        metrics = do_stats(-1, data=train_set)

        # Loop of Axplorer
        epoch_file = os.path.join(args.dump_path, "epoch.txt")
        temp_file = os.path.join(args.dump_path, "temperature.txt")
        if ckpt is not None:
            best_loss = run_state["best_loss"]
            n_epoch = ckpt["n_epoch"]
            temperature = ckpt["temperature"]
        else:
            best_loss = run_state["best_loss"]
            if os.path.isfile(epoch_file):
                with open(epoch_file, "r") as f:
                    n_epoch = int(f.read())
            else:
                n_epoch = 0
            if os.path.isfile(temp_file):
                with open(temp_file, "r") as f:
                    temperature = float(f.read())
            else:
                temperature = args.temperature

        def build_checkpoint():
            return {
                "seed": args.seed,
                # maybe useless
                "random_flip": {name: getattr(args, name) for name in RANDOM_FLIP_PARAMS},
                "n_epoch": n_epoch,
                "temperature": temperature,
                "run_state": {
                    "optimum_counter": optimum_counter,
                    "first_found": first_found,
                    "first_found_epoch": first_found_epoch,
                    "n_local_searches": n_local_searches,
                    "best_loss": best_loss,
                },
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_set": train_set,
                "test_set": test_set,
                "metrics": metrics,
                "rng": get_rng_states(args.device),
            }

        metric_file = os.path.join(args.dump_path, "metrics.csv")
        # which important metrics here?
        if os.path.isfile(metric_file) and os.path.getsize(metric_file) > 0:
            # restarted run: the initial row is already in metrics.csv, only record the command
            with open(os.path.join(args.dump_path, "command.txt"), "a") as f:
                f.write(f"{args.command}\n")
            # the crash may have happened after the checkpoint but before the metrics row of that epoch
            if ckpt is not None and ckpt["metrics"] is not None:
                last = last_logged_epoch(metric_file)
                if last is None or last < n_epoch:
                    logger.info(f"writing the missing metrics row of epoch {n_epoch}")
                    write_important_metrics(ckpt["metrics"], n_epoch, metric_file)
        else:
            write_important_metrics(metrics, n_epoch, metric_file, command=args.command)

        n_local_searches = run_state["n_local_searches"]

        if ckpt is not None:
            # restored last: everything above (env, model init, data) must not consume the restored streams
            set_rng_states(ckpt["rng"], args.device)
            del ckpt
        else:
            # first checkpoint, right after the initial data: a crash during epoch 0 resumes from here
            save_checkpoint(args.dump_path, build_checkpoint())

        for epoch in range(n_epoch, args.max_epochs):
            logger.info(f"==== Starting Epoch {n_epoch} =====")
            log_resources(f"Epoch {epoch} START")

            if args.device == "cuda":
                torch.cuda.empty_cache()
            elif args.device == "mps":
                torch.mps.empty_cache()

            # if args.model_ratio == 0, there is no training to be done
            # we simply need to edit some of the graphs in the training set with random flips
            if args.model_ratio == 1:
                # train the model on the current train set    
                # tokenize
                print("Tokenizing data")
                train_words = [env.tokenizer.encode(d) for d in train_set]
                test_words = [env.tokenizer.encode(d) for d in test_set]
                # data loaders
                train_dataset = CharDataset(train_words, args.max_len, stoi)
                test_dataset = CharDataset(test_words, args.max_len, stoi)
                force_release_memory()
                # -- Data used for training, so local search must been applied before! --

                if args.device == "cuda":
                    logger.info(
                        f"Memory allocated: {torch.cuda.memory_allocated(0)/(1024*1024):.2f}MB, reserved: {torch.cuda.memory_reserved(0)/(1024*1024):.2f}MB"
                    )
                elif args.device == "mps":
                    logger.info(
                        f"Memory allocated: {torch.mps.current_allocated_memory()/(1024*1024):.2f}MB, reserved: {torch.mps.driver_allocated_memory()/(1024*1024):.2f}MB"
                    )

                batch_loader = InfiniteDataLoader(train_dataset, batch_size=args.batch_size, pin_memory=args.device == "cuda", num_workers=0)
                try:
                    print(f"Training model for {args.num_eval_steps} steps with batch size {args.batch_size}")
                    best_loss, epoch_flops = train(model, args, batch_loader, optimizer, test_dataset, current_best_loss=best_loss)
                finally:
                    batch_loader.close()
                    del batch_loader
                log_resources(f"Epoch {epoch} AFTER_TRAIN")
                force_release_memory()

                logger.info(f"Sample with temperature {temperature} to {temperature+0.1*args.temp_span}")
                print(f"Sample with temperature {temperature} to {temperature+0.1*args.temp_span}")
                if args.device == "cuda":
                    torch.cuda.empty_cache()
                elif args.device == "mps":
                    torch.mps.empty_cache()

            else:
                epoch_flops = 0  # no training
                logger.info(f"No training, model_ratio=0: applying random flips to all the {len(train_set)} graphs of the training set")
                print(f"No training, model_ratio=0: applying random flips to all the {len(train_set)} graphs of the training set")

            # AFTER TRAIN: sample_and_score -> genera nuovi grafi con il modello allenato
            # Search & Score phase, BUT ALSO IMPROVEMENT:
            # sample_and_score -> do_score -> _do_score -> local_search
            # len(new_data) dovrebbe essere lo stesso ad ogni epoca
            if not use_random_flip:
                print(f"Sampling and scoring {args.num_samples_from_model} examples")
                new_data, search_stats = sample_and_score_NN(model, args, stoi, itos, env, temperature, args.temp_span)
            else:
                print(f"Flipping and scoring {len(train_set)} graphs")
                new_data, search_stats = sample_and_score_rnd_flip(train_set, args, env)
            log_resources(f"Epoch {epoch} AFTER_SAMPLE")
            n_local_searches += search_stats["num_local_searches"]

            if args.device == "cuda":
                torch.cuda.empty_cache()
            elif args.device == "mps":
                torch.mps.empty_cache()

            # Possible to add another generation method here and mix it before taking the best
            # Train e test set vengono aggiornati (SOVRASCRITTI)
            if not use_random_flip:
                train_set, test_set, inc_temp = update_datasets(args, new_data, train_set, test_set, train_data_path, test_data_path)
            else:
                # the population just evolves: the flipped (and locally searched) graphs replace it entirely
                train_set, inc_temp = new_data, False
                with open(train_data_path, "wb") as f:
                    pickle.dump(train_set, f)
            log_resources(f"Epoch {epoch} AFTER_UPDATE_DATASETS")
            force_release_memory()

            # Possible to add another generation method here and mix it before taking the best
            if inc_temp and args.inc_temp > 0.0:
                temperature += args.inc_temp

            # here metric is csv, so I can't add columns for optimum, but I can log it
            print("Doing stats on train set")
            metrics = do_stats(-1, data=train_set)
            if metrics is not None:
                metrics.update(search_stats)
                metrics["flops"] = epoch_flops
            # here i can check optimum?
            if exists_optimum and env.optimum is not None:
                if metrics["max"] >= env.optimum and not first_found:
                    # Il calcolo delle ricerche locali è corretto?
                    logger.info(f"Optimum {env.optimum} reached at epoch {n_epoch} AFTER {n_local_searches} local searches")
                    n_opt = sum(1 for d in new_data if d.score == env.optimum)
                    optimum_counter += n_opt
                    first_found = True
                    first_found_epoch = n_epoch

            n_epoch += 1
            # the checkpoint is the source of truth for a restart: it is written first, in one atomic step
            save_checkpoint(args.dump_path, build_checkpoint())
            # legacy files, kept in sync for the existing tools
            save_run_state(
                args.dump_path,
                {
                    "optimum_counter": optimum_counter,
                    "first_found": first_found,
                    "first_found_epoch": first_found_epoch,
                    "n_local_searches": n_local_searches,
                    "best_loss": best_loss,
                },
            )
            with open(epoch_file, "w") as f:
                f.write(str(n_epoch))
            with open(temp_file, "w") as f:
                f.write(str(temperature))

            print(f"Writing metrics to {metric_file}")
            write_important_metrics(metrics, n_epoch, metric_file)

            if n_epoch >= args.max_epochs:
                # Forse non serve salvare n_epochs quì, potrebbe essere ridondante
                logger.info(f"Stopping training. Number of optimums found: {optimum_counter} | Number of epochs: {n_epoch} | Number of local searches: {n_local_searches} | First optimum at epoch: {first_found_epoch}.")
                print(f"Stopping training. Number of optimums found: {optimum_counter} | Number of epochs: {n_epoch} | Number of local searches: {n_local_searches} | First optimum at epoch: {first_found_epoch}.")
                break
    except Exception:
        logger.exception("Training crashed with an unhandled exception")
        if args.device == "cuda" and torch.cuda.is_available():
            logger.error(
                f"CUDA memory at crash: allocated={torch.cuda.memory_allocated(0)/(1024*1024):.2f}MB, "
                f"reserved={torch.cuda.memory_reserved(0)/(1024*1024):.2f}MB, "
                f"max_allocated={torch.cuda.max_memory_allocated(0)/(1024*1024):.2f}MB"
            )
        raise
