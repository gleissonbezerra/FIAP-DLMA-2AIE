import os, sys
import argparse
import datetime 
import json

import torch
import torch_xla
import torch_xla.core.xla_model as xm

from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer, SFTConfig
from peft.utils import get_peft_model_state_dict

# For this:
from transformers import TrainerCallback 


from google.cloud import storage
from google.auth import default
from google.auth.exceptions import DefaultCredentialsError

# use spmd
import torch_xla.runtime as xr
xr.use_spmd()

parser = argparse.ArgumentParser()

parser.add_argument(
    "--tpu_topology",
    help="Topology to use for the TPUv5e (2x2, 2x4, 4x4)",
    default="4x4",
    type=str
)
parser.add_argument(
    "--model_name",
    help="Llama2 model name (meta-llama/Llama-2-7b-hf, meta-llama/Llama-2-13b-hf)",
    default="meta-llama/Llama-2-7b-hf",
    type=str
)

parser.add_argument(
    "--bucket_name",
    help="The name of the bucket you copied the model files to",
    required=True,
    type=str
)

parser.add_argument(
    "--bucket_prefix",
    help="Prefix for the bucket path where the dataset and models are stored",
    required=True,
    type=str
)

parser.add_argument(
    "--download_dataset_folder",
    type=str,
    required=True,
    help="Bucket folder containing the dataset JSON file(s). Default files are train.jsonl and val.jsonl",
)

parser.add_argument(
    "--train_dataset_filename",
    type=str,
    default="train.jsonl",
    help="Filename of the training dataset JSONL file (e.g., train.jsonl)",
)

parser.add_argument(
    "--val_dataset_filename",
    type=str,
    default="val.jsonl",
    help="Filename of the validation dataset JSONL file (e.g., val.jsonl)",
)

parser.add_argument(
    "--data_folder",
    type=str,
    default="dataset",
    help="Local folder to store training data",
)

parser.add_argument(
    "--output_folder",
    type=str,
    default="output",
    help="Local output folder name",
)

parser.add_argument(
    "--checkpoint_folder",
    type=str,
    default="output_ckpt",
    help="Local checkpoint folder name",
)
parser.add_argument(
    "--metrics_folder",
    type=str,
    default="metrics",
    help="Local JSON metrics folder name",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="Number of epochs to train",
)
parser.add_argument(
    "--merged_model_folder",
    type=str,
    default="merged_model",
    help="Upload checkpoint folder name",
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=32,
    help="Size of training batch",
)
parser.add_argument(
    "--metrics_file_name",
    type=str,
    default="training_metrics.json",
    help="Name of the JSON file to save training metrics.",
)



args = parser.parse_args()

GCS_PREFIX = "gs://"

def is_gcs_path(input_path: str) -> bool:
    return input_path.startswith(GCS_PREFIX)

def download_gcs_dir(gcs_dir: str, local_dir: str):
    """Download files in a GCS directory to a local directory.

    For example:
    download_gcs_dir(gs://bucket/foo, /tmp/bar)
    gs://bucket/foo/a -> /tmp/bar/a
    gs://bucket/foo/b/c -> /tmp/bar/b/c

    Arguments:
    gcs_dir: A string of directory path on GCS.
    local_dir: A string of local directory path.
    """
    if not is_gcs_path(gcs_dir):
        raise ValueError(f"{gcs_dir} is not a GCS path starting with gs://.")

    bucket_name = gcs_dir.split("/")[2]
    prefix = gcs_dir[len(GCS_PREFIX + bucket_name) :].strip("/")
    client = storage.Client()
    blobs = client.list_blobs(bucket_name, prefix=prefix)
    for blob in blobs:
        if blob.name[-1] == "/":
            continue
        file_path = blob.name[len(prefix) :].strip("/")
        local_file_path = os.path.join(local_dir, file_path)
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
        blob.download_to_filename(local_file_path)
        print (f'download of {local_file_path} complete')
    print (f'Show all files in directory {os.listdir(local_dir)}')

def upload_directory_with_transfer_manager(bucket_name, source_directory, blob_name_prefix, workers=8):
    """Upload every file in a directory, including all files in subdirectories.

    Each blob name is derived from the filename, not including the `directory`
    parameter itself. For complete control of the blob name for each file (and
    other aspects of individual blob metadata), use
    transfer_manager.upload_many() instead.
    """
    from pathlib import Path

    from google.cloud.storage import Client, transfer_manager

    storage_client = Client()
    bucket = storage_client.bucket(bucket_name)

    # Generate a list of paths (in string form) relative to the `directory`.
    # This can be done in a single list comprehension, but is expanded into
    # multiple lines here for clarity.

    # First, recursively get all files in `directory` as Path objects.
    directory_as_path_obj = Path(source_directory)
    paths = directory_as_path_obj.rglob("*")

    # Filter so the list only includes files, not directories themselves.
    file_paths = [path for path in paths if path.is_file()]

    # These paths are relative to the current working directory. Next, make them
    # relative to `directory`
    relative_paths = [path.relative_to(source_directory) for path in file_paths]

    # Finally, convert them all to strings.
    string_paths = [str(path) for path in relative_paths]

    print("Found {} files.".format(len(string_paths)))

    # Start the upload.
    print (f"source directory {source_directory}")
    results = transfer_manager.upload_many_from_filenames(
        bucket, string_paths, blob_name_prefix=blob_name_prefix, source_directory=source_directory, max_workers=workers
    )

    for name, result in zip(string_paths, results):
        # The results list is either `None` or an exception for each filename in
        # the input list, in order.

        if isinstance(result, Exception):
            print("Failed to upload {} due to exception: {}".format(name, result))
        else:
            print("Uploaded {} to {}/{}.".format(name, bucket.name, blob_name_prefix))

# class JsonMetricsCallback(TrainerCallback):
#     def __init__(self, metrics_file_path):
#         self.metrics_file_path = metrics_file_path
#         self.training_metrics = [] # List to store metrics
#         self.current_epoch = 0

#     # Method called at each logging step
#     def on_log(self, args, state, control, logs=None, **kwargs):
#         if logs is not None and xm.is_master_ordinal(): # Only the master process logs
#             # logs is a dictionary with metrics like 'loss', 'learning_rate', etc.
#             step_metrics = {
#                 "step": state.global_step,
#                 "epoch": state.epoch,
#                 "timestamp": str(datetime.datetime.now()),
#                 **logs # Adds all metrics from the logs dictionary
#             }
#             self.training_metrics.append(step_metrics)
#             print(f"Collected metrics at step {state.global_step}: {logs}")

#     # Method called when training ends
#     def on_train_end(self, args, state, control, **kwargs):
#         if xm.is_master_ordinal(): # Only the master process saves
#             print(f"Saving collected metrics to {self.metrics_file_path}")
#             with open(self.metrics_file_path, "w") as f:
#                 json.dump(self.training_metrics, f, indent=4)
#             print("Metrics saved locally.")


class JsonMetricsCallback(TrainerCallback):
    def __init__(self, metrics_file_path):
#         self.metrics_file_path = metrics_file_path
        self.training_metrics = [] # Unified list for all metrics

    # TRAINING METHODS (STEP BY STEP)
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and 'loss' in logs and xm.is_master_ordinal(): 
            step_metrics = {
                "type": "train_step",
                "step": state.global_step,
                "epoch": state.epoch,
                "timestamp": str(datetime.datetime.now()),
                **logs
            }
            self.training_metrics.append(step_metrics)
            print(f"Collected TRAIN metrics at step {state.global_step}: {logs}")
    
    # NEW: EVALUATION METHOD (END OF EPOCH)
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is not None and xm.is_master_ordinal():
            eval_metrics = {
                "type": "eval_epoch",
                "step": state.global_step,
                "epoch": state.epoch,
                "timestamp": str(datetime.datetime.now()),
                **metrics # The 'metrics' dictionary contains 'eval_loss', 'eval_runtime', etc.
            }
            self.training_metrics.append(eval_metrics)
            print(f"Collected EVAL metrics at step {state.global_step}: {metrics}")

    # END OF TRAINING METHOD (Saves the file)
    def on_train_end(self, args, state, control, **kwargs):
        if xm.is_master_ordinal():
            print(f"Saving collected metrics to {self.metrics_file_path}")
            with open(self.metrics_file_path, "w") as f:
                json.dump(self.training_metrics, f, indent=4)
            print("Metrics saved locally.")
    
def main():


    print("--- Arguments ---")

    for arg_name, arg_value in vars(args).items():
        print(f'{arg_name} = {arg_value}')
    
    
    # x = args.tpu_topology.split("x")

    # tpu_topology_x = int(x[0])
    # tpu_topology_y = int(x[1])

    # print (f'TPU topology is ({tpu_topology_x}, {tpu_topology_y})')
    # print (f'Model name is {args.model_name}')
    # print (f'HF_TOKEN = {os.environ["HF_TOKEN"]}')

    print("\n--- GCP Credentials Verification ---")
    try:
        credentials, project = default()
        print(f"Default credentiails found. Project: {project}")
        
        # Attempt to get the service account email
        if hasattr(credentials, 'service_account_email') and credentials.service_account_email:
            print(f"Service Account (service_account_email): {credentials.service_account_email}")
        elif hasattr(credentials, 'client_id') and credentials.client_id:
            print(f"ID (client_id): {credentials.client_id}")
        else:
            print("It wasn't possible to determine the service account email or client ID directly from the credentials.")
        
        # # Verify if credentials are authenticated
        # if credentials.valid:
        #     print("Credentials are valid.")
        # else:
        #     print("Credentials can be expired or invalid. Try to reauthenticate.")

    except DefaultCredentialsError:
        print("ERROR: No default GCP credentials found. Your environment is not authenticated to GCP.")
        print("Ensure the GKE node's service account is configured correctly.")
    except Exception as e:
        print(f"ERROR checking GCP credentials: {e}")
    print("--- End of GCP Credential Verification ---\n")


    # # 1. Crie um arquivo de teste local
    # TEST_DIR = "/tmp/test_gcs_upload"
    # os.makedirs(TEST_DIR, exist_ok=True)
    # with open(os.path.join(TEST_DIR, "dummy_file.txt"), "w") as f:
    #     f.write("Test content.")

    # # Use the values that failed in your log
    # BUCKET_NAME = "cogthings-finetuning-lab" 
    # PREFIX_TEST = "custom-training/TPU/teste_manual/" 

    # print(f"\n--- Starting Manual Test for gs://{BUCKET_NAME}/{PREFIX_TEST} ---")

    # upload_directory_with_transfer_manager(
    #     bucket_name=BUCKET_NAME,
    #     source_directory=TEST_DIR,
    #     blob_name_prefix=PREFIX_TEST
    # )

    BATCH_SIZE = args.batch_size
           
    
    # Create output folders
    if not os.path.exists(f"/tmp/{args.output_folder}"):
        os.makedirs(f"/tmp/{args.output_folder}")
    if not os.path.exists(f"/tmp/{args.checkpoint_folder}"):
        os.makedirs(f"/tmp/{args.checkpoint_folder}")
    if not os.path.exists(f"/tmp/{args.metrics_folder}"):
        os.makedirs(f"/tmp/{args.metrics_folder}")
    if not os.path.exists(f"/tmp/{args.data_folder}"):
        os.makedirs(f"/tmp/{args.data_folder}")

    device = torch_xla.device
    # device = xm.xla_device()
    
    # Set tokenizer parallelism to false to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    #tokenizer = AutoTokenizer.from_pretrained(DL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print ('Loaded tokenizer')
    # base_model = AutoModelForCausalLM.from_pretrained(DL_DIR, torch_dtype=torch.bfloat16)
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
    print ('Loaded base model')

    def format_chat_template(sample):
        sample["text"] = tokenizer.apply_chat_template(sample["messages"], tokenize=False, add_generation_prompt=False)
        return sample

    # Set LoRA configuration
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["k_proj", "v_proj"],
    )
    
    # Required when using Llama, as the tokenizer has no padding
    tokenizer.pad_token = tokenizer.eos_token

    # # Load the dataset and format it for training.
    # data = load_dataset("Abirate/english_quotes", split="train")
    # max_seq_length = 512
    # print ('Loaded dataset')

    TRAIN_DATASET_LOCAL_DIR = f"/tmp/{args.data_folder}"
    REMOTE_DATASET_PATH = "gs://"+args.bucket_name+"/"+args.bucket_prefix+"/"+args.download_dataset_folder # Path to the remote dataset (GCS)
    
    print(f"\n--- Downloading dataset from {REMOTE_DATASET_PATH} ---")
    download_gcs_dir(REMOTE_DATASET_PATH, TRAIN_DATASET_LOCAL_DIR)
    print("--- Download Complete ---")
        

    data_files = {
        "train": os.path.join(TRAIN_DATASET_LOCAL_DIR, args.train_dataset_filename),
        "validation": os.path.join(TRAIN_DATASET_LOCAL_DIR, args.val_dataset_filename)
    }

    print(f"Loading training and validation dataset from JSONL files: {data_files}")

    data = load_dataset("json", data_files=data_files)

    print("Dataset loaded successfully.")

    train_dataset = data["train"]
    eval_dataset = data["validation"]

    max_seq_length = 512
    print (f'Loaded dataset: Train size = {len(train_dataset)}, Validation size = {len(eval_dataset)}')


    # Set up the FSDP config. To enable FSDP via SPMD, set xla_fsdp_v2 to True.
    fsdp_config = {"fsdp_transformer_layer_cls_to_wrap": [
            "LlamaDecoderLayer"
        ],
        "xla": True,
        "xla_fsdp_v2": True,
        "xla_fsdp_grad_ckpt": True}

    OUTPUT_DIR=f"/tmp/{args.output_folder}"
    CHECKPOINT_DIR=f"/tmp/{args.checkpoint_folder}"
    METRICS_DIR=f"/tmp/{args.metrics_folder}"

    adapter_model_id = "adapter_model"
    adapter_path = f"{CHECKPOINT_DIR}/{adapter_model_id}"

    if not os.path.exists(adapter_path):
        os.makedirs(adapter_path)
    
    training_config=SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=args.epochs,
        max_steps=-1,
        output_dir=OUTPUT_DIR,
        optim="adafactor",
        logging_steps=1,
        dataloader_drop_last = True,
        fsdp="full_shard",
        fsdp_config=fsdp_config,
        max_length=max_seq_length,
        packing=False,
        save_strategy="epoch",
        save_total_limit=1,
        eval_strategy="epoch", 
        do_eval=False,                 
        load_best_model_at_end=True, 
        metric_for_best_model="eval_loss", 
        )


    metrics_local_path = os.path.join(METRICS_DIR, args.metrics_file_name)
    json_metrics_callback = JsonMetricsCallback(metrics_file_path=metrics_local_path)


    # Finally, set up the trainer and train the model.
    # trainer = SFTTrainer(
    #     model=base_model,
    #     train_dataset=data,
    #     args=training_config,
    #     peft_config=lora_config,
    #     callbacks=[json_metrics_callback],
    # )

    #print("Starting training...")

    trainer = SFTTrainer(
        model=base_model,
        train_dataset=train_dataset, # Training dataset
        eval_dataset=eval_dataset,   # <-- NEW: Validation dataset
        args=training_config,
        peft_config=lora_config,
        callbacks=[json_metrics_callback],
        formatting_func=format_chat_template,
    )

    print("Starting training...")

    # train
    trainer.train()
    
    print("Training complete!")

    # Paths definition

    metrics_path = f"{METRICS_DIR}" 

    # --- 1. SAVE THE LoRA ADAPTER (THE ONLY SAFE WAY in XLA/FSDP) ---
    
    # Uses the utility function to extract only the PEFT adapter tensors
    # This function internally handles gathering the tensors to the CPU.
    state_dict = get_peft_model_state_dict(trainer.model)
    
    # Removes bfloat16 -> float32 conversion to save memory and maintain dtype.
    # It is a common practice in XLA/FSDP.
    for k, v in state_dict.items():
        if v.dtype == torch.bfloat16:
            state_dict[k] = v.to(torch.bfloat16)


    # xm.save is asynchronous and uses master_only=True to control writing to disk
    # without the need for a subsequent xm.rendezvous to disk.
    xm.save(state_dict, os.path.join(adapter_path, "adapter_model.bin"), master_only=True)

    merged_model_id = "merged_model"
    merged_model_path = f"{CHECKPOINT_DIR}/{merged_model_id}"

    if xm.is_master_ordinal():

        print(f"Master process saving adapter config to {adapter_path}")
        # trainer.model.config.save_pretrained(adapter_path)
        trainer.model.peft_config["default"].save_pretrained(adapter_path) 
        print("Adapter weights and config saved successfully.")

        os.makedirs(merged_model_path, exist_ok=True)
        tokenizer.save_pretrained(merged_model_path)
        print("Tokenizer saved successfully.")
    
        try:
            # Re-load the base model (on CPU)
            base_model_for_merge = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
            
            # Load the adapter from disk and merge
            peft_model_for_merge = PeftModel.from_pretrained(base_model_for_merge, adapter_path)
            merged_model = peft_model_for_merge.merge_and_unload()
            
            # Save the merged model (without the need for XLA)
            merged_model.save_pretrained(merged_model_path, safe_serialization=False)
            print("Model MERGED and saved locally.")
        
        except RuntimeError as e:
            print(f"WARNING: MERGE FAILED due to host memory limitations. Skipping merge. Error: {e}")
    
        # --- 4. UPLOAD TO GCS ---

        # Upload merged model files (includes the tokenizer)
        OUTPUT_PREFIX=f"{args.bucket_prefix}/{args.merged_model_folder}/{merged_model_id}/"
        upload_directory_with_transfer_manager(bucket_name=args.bucket_name, source_directory=merged_model_path,
                                               blob_name_prefix=OUTPUT_PREFIX)
        print ('Uploaded merged model files (or tokenizer if merge failed)')

        # Upload adapter files (LoRA weights)
        OUTPUT_PREFIX=f"{args.bucket_prefix}/{args.merged_model_folder}/{adapter_model_id}/"
        upload_directory_with_transfer_manager(bucket_name=args.bucket_name, source_directory=adapter_path,
                                               blob_name_prefix=OUTPUT_PREFIX)
        print ('Uploaded adapter model files')

        # Upload of the metrics JSON file
        OUTPUT_PREFIX=f"{args.bucket_prefix}/{args.metrics_folder}/"
        upload_directory_with_transfer_manager(bucket_name=args.bucket_name, source_directory=metrics_path,
                                               blob_name_prefix=OUTPUT_PREFIX)
        print(f"Uploaded metrics JSON")

    else:
        print(f"Process {xm.process_index()} skipped model and metrics upload (only master uploads).")

    # Ensures all XLA chips finish communication before exiting
    # xm.master_print("Synchronizing all XLA processes before exit.")
    # xm.rendezvous("job_exit")

    print ('Exiting job')
    sys.exit(0)


if __name__ == "__main__":
    main()
     