import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
import pickle


class ResumeDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray, tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        labels = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.FloatTensor(labels)
        }


class MultiLabelTransformerClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super(MultiLabelTransformerClassifier, self).__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        
        hidden_size = self.transformer.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        
        logits = self.classifier(pooled_output)
        
        return {
            'logits': logits,
            'attentions': outputs.attentions,
            'hidden_states': outputs.last_hidden_state
        }


class ResumeClassifier:
    def __init__(self, model_name: str = "bert-base-uncased", num_labels: int = 25, 
                 max_length: int = 512, device: str = None):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = MultiLabelTransformerClassifier(model_name, num_labels)
        self.model.to(self.device)
        
        self.label_names = None
        
    def prepare_data_loaders(self, train_texts: List[str], train_labels: np.ndarray,
                            val_texts: List[str], val_labels: np.ndarray,
                            batch_size: int = 16) -> Tuple[DataLoader, DataLoader]:
        train_dataset = ResumeDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        val_dataset = ResumeDataset(val_texts, val_labels, self.tokenizer, self.max_length)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 10, learning_rate: float = 2e-5, 
              warmup_steps: int = 500, weight_decay: float = 0.01):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, 
                                     weight_decay=weight_decay)
        
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=warmup_steps, 
            num_training_steps=total_steps
        )
        
        criterion = nn.BCEWithLogitsLoss()
        
        best_val_loss = float('inf')
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            train_steps = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(input_ids, attention_mask)
                logits = outputs['logits']
                
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                train_steps += 1
                
                progress_bar.set_postfix({'loss': train_loss / train_steps})
            
            avg_train_loss = train_loss / train_steps
            
            val_loss, val_accuracy = self.evaluate(val_loader)
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model("best_model.pt")
                print("Model saved!")
        
        return history
    
    def evaluate(self, data_loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        criterion = nn.BCEWithLogitsLoss()
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                logits = outputs['logits']
                
                loss = criterion(logits, labels)
                total_loss += loss.item()
                
                predictions = torch.sigmoid(logits) > 0.5
                total_correct += (predictions == labels).float().mean().item()
                total_samples += 1
        
        avg_loss = total_loss / len(data_loader)
        avg_accuracy = total_correct / total_samples
        
        return avg_loss, avg_accuracy
    
    def predict(self, texts: List[str], threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray, List]:
        self.model.eval()
        
        dataset = ResumeDataset(
            texts, 
            np.zeros((len(texts), self.num_labels)),
            self.tokenizer, 
            self.max_length
        )
        data_loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        all_predictions = []
        all_probabilities = []
        all_attentions = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                logits = outputs['logits']
                
                probabilities = torch.sigmoid(logits).cpu().numpy()
                predictions = (probabilities > threshold).astype(int)
                
                all_predictions.append(predictions)
                all_probabilities.append(probabilities)
                all_attentions.append(outputs['attentions'])
        
        predictions = np.vstack(all_predictions)
        probabilities = np.vstack(all_probabilities)
        
        return predictions, probabilities, all_attentions
    
    def get_attention_weights(self, text: str) -> Dict:
        self.model.eval()
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
        
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        attentions = [att[0].cpu().numpy() for att in outputs['attentions']]
        
        return {
            'tokens': tokens,
            'attentions': attentions,
            'logits': outputs['logits'][0].cpu().numpy()
        }
    
    def save_model(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'num_labels': self.num_labels,
            'max_length': self.max_length,
            'label_names': self.label_names
        }, path)
        
        self.tokenizer.save_pretrained(path + "_tokenizer")
    
    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model_name = checkpoint['model_name']
        self.num_labels = checkpoint['num_labels']
        self.max_length = checkpoint['max_length']
        self.label_names = checkpoint.get('label_names', None)
        
        self.model = MultiLabelTransformerClassifier(self.model_name, self.num_labels)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        
        self.tokenizer = AutoTokenizer.from_pretrained(path + "_tokenizer")


if __name__ == "__main__":
    classifier = ResumeClassifier(num_labels=5)
    print(f"Model initialized on {classifier.device}")
    print(f"Transformer: {classifier.model_name}")
