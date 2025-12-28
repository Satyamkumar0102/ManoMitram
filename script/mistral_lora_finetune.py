"""
LoRA Fine-tuning Script for Mistral (ManoMitram empathy adapter) — Patched + auto-target detection + fallback
- Periodic checkpoint saves
- Safe tokenizer/model resizing when adding pad token
- Robust final save in a finally block
- Automatic detection of LoRA target modules from model parameter names
- If auto-detection picks a custom attention module (like MistralAttention), fallback will scan for torch.nn.Linear submodules
- Debug prints showing trainable params before training
"""
import argparse
import json
import math
import os
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

PROMPT_TEMPLATE = (
    "<|system|>You are ManoMitram, an empathetic and culturally aware mental health assistant for Indian users. "
    "Use the conversation and respond in a warm, validating, and safe way. Do not diagnose or give medical advice.\n\n"
    "<|conversation|>\n{conversation}\n\n<|assistant|>"
)

MAX_LENGTH = 512


def load_jsonl_as_dataset(path):
    records = []
    # use utf-8-sig to gracefully handle BOM if present
    with open(path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except Exception as e:
                # skip malformed lines but print a warning
                print(f"Warning: skipping malformed line: {e}")
                continue
            # build conversation text by concatenating turns
            conv_turns = []
            for turn in j.get('conversation', []):
                role = turn.get('role', 'user')
                text = turn.get('text', '')
                conv_turns.append(f"{role}: {text}")
            conversation = "\n".join(conv_turns)
            records.append({
                'conversation': conversation,
                'response': ''
            })
    return Dataset.from_list(records)

# inside make_supervised_examples, return also 'response_length' or 'target_start'
# Simpler: store input_text_prompt and assistant_text separately

def make_supervised_examples(dataset, tokenizer):
    examples = []
    for item in dataset:
        conv = item['conversation']
        # get last_assistant as you do
        prompt = PROMPT_TEMPLATE.format(conversation=conv)
        assistant = ''  # may be ''
        input_text = prompt + assistant
        tokenized = tokenizer(input_text, truncation=True, max_length=MAX_LENGTH)
        prompt_tokenized = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH)
        prompt_len = len(prompt_tokenized['input_ids'])

        examples.append({
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'prompt_len': prompt_len
        })
    return Dataset.from_list(examples)

def data_collator(batch, pad_token_id):
    input_ids = [torch.tensor(x['input_ids'], dtype=torch.long) for x in batch]
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    # create labels filled with -100
    labels = torch.full_like(input_ids, -100)
    for i, item in enumerate(batch):
        prompt_len = item.get('prompt_len', 0)
        seq_len = len(item['input_ids'])
        # labels only for assistant tokens: from prompt_len to seq_len-1
        labels[i, prompt_len:prompt_len+ (seq_len - prompt_len)] = input_ids[i, prompt_len:seq_len]
    attention_mask = (input_ids != pad_token_id).long()
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}

def detect_target_module_substrings(model, verbose=True):
    """
    Scan model parameter names and return a list of substrings likely to match attention/proj modules.
    This is used to construct a robust LoraConfig.target_modules list that actually matches model internals.
    """
    # common candidate substrings used in transformer implementations
    candidates = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "qkv_proj", "c_attn", "self_attn", "attn",
        "proj", "mlp", "fc1", "fc2", "wo", "wi", "wq", "wv", "w1", "w2", "w3"
    ]

    pname = " ".join([n for n, _ in model.named_parameters()])  # single string to quick-search
    found = []
    for c in candidates:
        if c in pname:
            found.append(c)

    if verbose:
        if found:
            print("Auto-detected target module substrings for LoRA:", found)
        else:
            print("Auto-detection found no obvious target substrings. Will fall back to a broad candidate list.")

    # If nothing found, return a safe fallback (broad) so at least something gets matched; user can refine later.
    if not found:
        fallback = ["q_proj", "k_proj", "v_proj", "o_proj", "self_attn", "c_attn", "qkv_proj", "proj", "attn", "mlp"]
        return fallback
    return found

def count_trainable_params(model):
    total = 0
    trainable = 0
    names = []
    for n, p in model.named_parameters():
        # some param objects can be meta/offloaded; guard against None-like
        try:
            num = p.numel()
        except Exception:
            continue
        total += num
        if p.requires_grad:
            trainable += num
            names.append(n)
    return total, trainable, names


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./manomitam_lora')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--save_steps', type=int, default=50, help='save every N steps (small for debugging)')
    parser.add_argument('--max_steps', type=int, default=None, help='optional: limit total optimization steps for debugging')
    args = parser.parse_args()

    # make sure output dir exists and print absolute path
    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    print('Output dir (absolute):', args.output_dir)

    print('Loading tokenizer and model...')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)

    # ensure tokenizer has pad token
    added_tokens = False
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        added_tokens = True
        print("Added pad token to tokenizer.")

    # Load model (device_map='auto' helps distribute large models) and prepare for k-bit/efficient training
    # NOTE: if you hit meta-tensor resize warnings, try loading with device_map=None for resize step (see commentary earlier).
    model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map='auto', trust_remote_code=True)

    # If we added tokens to tokenizer, we must resize model embeddings BEFORE prepare_model_for_kbit_training
    if added_tokens:
        try:
            model.resize_token_embeddings(len(tokenizer))
            print("Resized model token embeddings to", len(tokenizer))
        except Exception as e:
            # print but continue; we'll attempt to proceed
            print("Warning resizing embeddings:", e)

    # prepare k-bit training
    model = prepare_model_for_kbit_training(model)

    # Auto-detect likely target module substrings for LoRA
    target_substrings = detect_target_module_substrings(model, verbose=True)

    # ------------------- LoRA setup with fallback for custom modules -------------------
    from collections import OrderedDict

    def find_linear_submodule_names(model, max_show=200):
        """Return a list of 'last-name' substrings for torch.nn.Linear submodules.
        Example: model.layers.0.attention.q_proj -> 'q_proj'
        """
        linear_names = []
        detailed = []
        for full_name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                # get last token of full_name (after last dot), use that as substring
                last = full_name.split('.')[-1]
                linear_names.append(last)
                detailed.append(full_name)
        # preserve order and uniqueness
        uniq = list(OrderedDict.fromkeys(linear_names))
        return uniq, detailed[:max_show]

    # try primary detected substrings first
    lora_target_candidates = target_substrings  # auto-detected earlier

    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=lora_target_candidates,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    try:
        model = get_peft_model(model, lora_config)
        print('Model wrapped with LoRA adapter (using auto-detected target substrings).')
    except Exception as e:
        print("PEFT get_peft_model failed with auto-detected target substrings:", e)
        print("Attempting fallback: scanning model for torch.nn.Linear submodules and retrying.")
        # find linear submodule name substrings
        linear_substrings, sample_full_names = find_linear_submodule_names(model)
        if not linear_substrings:
            print("Fallback scan found NO torch.nn.Linear submodules! Cannot apply LoRA automatically.")
            print("Sample module names for debugging (first 200):")
            cnt = 0
            for n, _ in model.named_modules():
                print("  MODULE:", n)
                cnt += 1
                if cnt >= 200:
                    break
            raise RuntimeError("No Linear submodules found — aborting LoRA injection fallback.")
        print("Fallback will try these linear substrings (unique, last-name):", linear_substrings[:50])
        print("Sample full module names (first 50):")
        for n in sample_full_names[:50]:
            print("  ", n)

        # create a new lora_config with the linear substrings
        lora_config_fb = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=linear_substrings,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        try:
            model = get_peft_model(model, lora_config_fb)
            print("Model wrapped with LoRA adapter using fallback linear_substrings.")
        except Exception as e2:
            print("Fallback get_peft_model also failed:", e2)
            print("You should try upgrading peft (pip install -U peft) or manually specifying correct target_modules.")
            raise
    # ------------------------------------------------------------------------------------

    # load dataset
    print('Loading dataset...')
    raw_ds = load_jsonl_as_dataset(args.data_path)

    # convert to supervised examples
    print('Tokenizing and preparing supervised examples...')
    supervised_ds = make_supervised_examples(raw_ds, tokenizer)

    # DEBUG: inspect supervised dataset
    print('DEBUG: supervised_ds length =', len(supervised_ds))
    try:
        sample = supervised_ds[0]
        print('DEBUG: sample keys:', list(sample.keys()))
        if 'input_ids' in sample:
            print('DEBUG: first sample input_ids length =', len(sample['input_ids']))
        else:
            for k, v in sample.items():
                try:
                    print(f"DEBUG: sample {k} type={type(v)} len(if list)={(len(v) if hasattr(v, '__len__') else 'n/a')}")
                except Exception:
                    print('DEBUG: cannot inspect sample field', k)
    except Exception as e:
        print('DEBUG: error inspecting supervised_ds:', e)

    # split into train/validation
    total = len(supervised_ds)
    val_size = max(1, int(0.05 * total))
    train_size = total - val_size
    train_ds = supervised_ds.select(range(0, train_size))
    val_ds = supervised_ds.select(range(train_size, train_size + val_size))

    print(f"DEBUG: total examples={total}, train={train_size}, val={val_size}")

    # define training args (debug friendly)
    ta_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        num_train_epochs=args.epochs,
        logging_steps=1,
        learning_rate=args.learning_rate,
        fp16=torch.cuda.is_available(),
        save_total_limit=3,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to=["none"],  # avoid accidental wandb or other reporting
        remove_unused_columns=False,
    )
    if args.max_steps is not None:
        ta_kwargs['max_steps'] = args.max_steps

    training_args = TrainingArguments(**ta_kwargs)

    # trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda x: data_collator(x, tokenizer.pad_token_id),
    )

    # ---------------- DEBUG BLOCK: print trainable param summary BEFORE training ----------------
    total_params, trainable_params, trainable_names = count_trainable_params(model)
    print("DEBUG: total params:", total_params)
    print("DEBUG: trainable params:", trainable_params)
    print("DEBUG: number of trainable parameter tensors:", len(trainable_names))
    if trainable_params > 0:
        print("DEBUG: first 50 trainable parameter names:")
        for n in trainable_names[:50]:
            print("  TRAINABLE:", n)
    else:
        # If no trainable params found, print a short sample of parameter names to help debugging
        print("DEBUG: No trainable parameters detected. Showing a sample of parameter names to inspect model structure:")
        sample_print = 0
        for n, _ in model.named_parameters():
            print("  PARAM:", n)
            sample_print += 1
            if sample_print >= 100:
                break

    print("DEBUG: train dataset length:", len(train_ds))
    print("DEBUG: val dataset length:", len(val_ds))
    bs = training_args.per_device_train_batch_size
    print("DEBUG: batch size:", bs)
    grad_acc = training_args.gradient_accumulation_steps
    print("DEBUG: grad_acc:", grad_acc)
    steps_per_epoch = math.ceil(len(train_ds) / max(1, (bs * grad_acc)))
    print("DEBUG: approx steps per epoch:", steps_per_epoch)
    print("DEBUG: max_steps:", getattr(training_args, "max_steps", None))
    print("DEBUG: num_train_epochs:", getattr(training_args, "num_train_epochs", None))
    print("DEBUG: save_steps:", getattr(training_args, "save_steps", None))
    print("DEBUG: torch.cuda.is_available():", torch.cuda.is_available())
    print("DEBUG: torch.cuda.device_count():", torch.cuda.device_count())
    # ---------------------------------------------------------------------------------------------

    # train with robust saving
    try:
        print("Starting training...")
        trainer.train()
    except Exception as e:
        print("Exception during trainer.train():", e)
        # re-raise after attempting save in finally
        raise
    finally:
        # attempt to save LoRA adapter / model state even if training failed
        try:
            # If model is a peft PeftModel, save_pretrained will store adapters
            model.save_pretrained(args.output_dir)
            # save tokenizer too
            tokenizer.save_pretrained(args.output_dir)
            print('LoRA adapter and tokenizer saved to', args.output_dir)
        except Exception as e:
            print("Failed to save model in finally block:", e)
