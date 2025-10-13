import argparse
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
from transformers import DataCollatorForTokenClassification
from torch.utils.data import Dataset
import torch
import numpy as np
import random
from sklearn.metrics import precision_recall_fscore_support


class NERDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, label2id, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        word_labels = self.labels[idx]

        encoding = self.tokenizer(
            text.split(),
            is_split_into_words=True,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_offsets_mapping=False
        )

        labels = []
        word_ids = encoding.word_ids() # use word_ids to align labels
        previous_word_id = None

        # Word labeling logic
        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            else:
                label = word_labels[word_id]
                if label == "O":
                    labels.append(self.label2id[label])
                else:
                    # If token is part of same word, put I-ANIMAL 
                    if word_id != previous_word_id:
                        labels.append(self.label2id["B-ANIMAL"])
                    else:
                        labels.append(self.label2id["I-ANIMAL"])
                previous_word_id = word_id

        encoding = {k: torch.tensor(v) for k, v in encoding.items()}
        encoding["labels"] = torch.tensor(labels)
        return encoding


def generate_synthetic_data(num_samples=1000, split_ratio=0.8):
    # Generate data for model training
    animals = ['dog', 'cat', 'horse', 'spider', 'butterfly', 'chicken', 'sheep', 'cow', 'squirrel', 'elephant']
    templates = [
        "There is a {} in the picture.",
        "The image shows a {}.",
        "I see a {} in this photo.",
        "Is there a {}?",
        "Look at the {}.",
        "The animal is a {}.",
        "I saw a {} running.", 
        "The {} is in the field."
    ]

    texts, labels_list = [], [] # list of label sequences for each text

    for _ in range(num_samples):
        animal = random.choice(animals)
        text = random.choice(templates).format(animal)
        # Simple labeling: 0=O, 1=B-ANIMAL
        words = text.split()
        labels = ["O"] * len(words)
        for i, word in enumerate(words):
            if word.strip('.,!?') == animal:
                labels[i] = "B-ANIMAL"
        texts.append(text)
        labels_list.append(labels)

    split = int(split_ratio * num_samples)
    return texts[:split], labels_list[:split], texts[split:], labels_list[split:]



def compute_metrics(eval_pred):
    # Compute main metrics
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    true_labels, pred_labels = [], []
    for pred, lab in zip(predictions, labels):
        for p, l in zip(pred, lab):
            if l != -100:
                true_labels.append(l)
                pred_labels.append(p)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average='weighted', zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def main(args):
    # Generate dataset
    train_texts, train_labels, val_texts, val_labels = generate_synthetic_data(args.num_samples)

    # Put labels
    label_list = ["O", "B-ANIMAL", "I-ANIMAL"]
    label2id = {label: i for i, label in enumerate(label_list)}

    # Load tokkenizer and model
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(label_list),
        id2label={i: l for i, l in enumerate(label_list)},
        label2id=label2id
    )

    # Create datasets
    train_dataset = NERDataset(train_texts, train_labels, tokenizer, label2id)
    val_dataset = NERDataset(val_texts, val_labels, tokenizer, label2id)

    data_collator = DataCollatorForTokenClassification(tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",       # metrics after every epoch
        save_strategy="epoch",       # model saving
        logging_strategy="epoch",           
        logging_dir="./logs",               
        load_best_model_at_end=True, # load best model
        metric_for_best_model="f1",         
        greater_is_better=True,      # the better f1 the better model
        report_to="none",                   
    )


    # Trainer with metrics
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    # Model training 
    trainer.train()

    # Model saving
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--output_dir', type=str, default='./ner_model')
    args = parser.parse_args()
    main(args)
