import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import torch
from lime.lime_text import LimeTextExplainer


class ExplainabilityAnalyzer:
    def __init__(self, model, tokenizer, label_names: List[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.label_names = label_names
        self.device = next(model.parameters()).device
        
    def get_attention_weights(self, text: str, layer: int = -1) -> Tuple[List[str], np.ndarray]:
        self.model.eval()
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=512,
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
        
        attention = outputs['attentions'][layer][0]
        attention = attention.mean(dim=0).cpu().numpy()
        
        valid_length = attention_mask[0].sum().item()
        tokens = tokens[:valid_length]
        attention = attention[:valid_length, :valid_length]
        
        token_importance = attention[0, :]
        
        return tokens, token_importance
    
    def visualize_attention(self, text: str, save_path: str = None, top_k: int = 20):
        tokens, importance = self.get_attention_weights(text)
        
        token_importance_pairs = list(zip(tokens, importance))
        token_importance_pairs = [(t, imp) for t, imp in token_importance_pairs 
                                 if t not in ['[CLS]', '[SEP]', '[PAD]']]
        token_importance_pairs.sort(key=lambda x: x[1], reverse=True)
        
        top_tokens = token_importance_pairs[:top_k]
        tokens_to_plot = [t[0] for t in top_tokens]
        importance_to_plot = [t[1] for t in top_tokens]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(tokens_to_plot)), importance_to_plot)
        plt.yticks(range(len(tokens_to_plot)), tokens_to_plot)
        plt.xlabel('Attention Weight')
        plt.title(f'Top {top_k} Important Tokens by Attention Weight')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
        
        return top_tokens
    
    def get_lime_explanation(self, text: str, predicted_class: int, num_features: int = 10) -> Dict:
        def predict_proba(texts):
            self.model.eval()
            predictions = []
            
            for t in texts:
                encoding = self.tokenizer(
                    t,
                    add_special_tokens=True,
                    max_length=512,
                    padding='max_length',
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(input_ids, attention_mask)
                    probs = torch.sigmoid(outputs['logits']).cpu().numpy()[0]
                    predictions.append(probs)
            
            return np.array(predictions)
        
        explainer = LimeTextExplainer(class_names=self.label_names)
        
        explanation = explainer.explain_instance(
            text, 
            predict_proba, 
            num_features=num_features,
            labels=[predicted_class]
        )
        
        return {
            'explanation': explanation,
            'features': explanation.as_list(label=predicted_class)
        }
    
    def visualize_lime_explanation(self, text: str, predicted_class: int, 
                                   save_path: str = None, num_features: int = 10):
        result = self.get_lime_explanation(text, predicted_class, num_features)
        features = result['features']
        
        words = [f[0] for f in features]
        weights = [f[1] for f in features]
        
        colors = ['green' if w > 0 else 'red' for w in weights]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(words)), weights, color=colors, alpha=0.7)
        plt.yticks(range(len(words)), words)
        plt.xlabel('Feature Weight')
        plt.title(f'LIME Explanation for {self.label_names[predicted_class]}')
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
        
        return features
    
    def get_gradient_based_importance(self, text: str, predicted_class: int) -> Tuple[List[str], np.ndarray]:
        self.model.eval()
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        embeddings = self.model.transformer.embeddings.word_embeddings(input_ids)
        embeddings.requires_grad = True
        
        outputs = self.model.transformer(
            inputs_embeds=embeddings,
            attention_mask=attention_mask
        )
        
        pooled_output = outputs.last_hidden_state[:, 0, :]
        logits = self.model.classifier(pooled_output)
        
        target_logit = logits[0, predicted_class]
        target_logit.backward()
        
        gradients = embeddings.grad[0].cpu().numpy()
        importance = np.linalg.norm(gradients, axis=1)
        
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        valid_length = attention_mask[0].sum().item()
        
        tokens = tokens[:valid_length]
        importance = importance[:valid_length]
        
        return tokens, importance
    
    def generate_explanation_report(self, text: str, predictions: np.ndarray, 
                                   probabilities: np.ndarray) -> Dict:
        predicted_labels = [self.label_names[i] for i, pred in enumerate(predictions) if pred == 1]
        predicted_probs = {self.label_names[i]: prob for i, prob in enumerate(probabilities) if predictions[i] == 1}
        
        explanations = {}
        
        for label_idx, label_name in enumerate(predicted_labels):
            actual_idx = self.label_names.index(label_name)
            
            tokens, attention_importance = self.get_attention_weights(text)
            tokens, gradient_importance = self.get_gradient_based_importance(text, actual_idx)
            
            token_importance_pairs = list(zip(tokens, attention_importance))
            token_importance_pairs = [(t, imp) for t, imp in token_importance_pairs 
                                     if t not in ['[CLS]', '[SEP]', '[PAD]']]
            token_importance_pairs.sort(key=lambda x: x[1], reverse=True)
            
            top_10_tokens = token_importance_pairs[:10]
            
            explanations[label_name] = {
                'probability': predicted_probs[label_name],
                'top_contributing_tokens': top_10_tokens,
                'explanation': f"This resume was classified as '{label_name}' with {predicted_probs[label_name]*100:.2f}% confidence. "
                              f"Key contributing factors: {', '.join([t[0] for t in top_10_tokens[:5]])}"
            }
        
        return {
            'predicted_labels': predicted_labels,
            'probabilities': predicted_probs,
            'detailed_explanations': explanations,
            'summary': self._generate_summary(predicted_labels, predicted_probs)
        }
    
    def _generate_summary(self, labels: List[str], probs: Dict[str, float]) -> str:
        if len(labels) == 0:
            return "No labels predicted for this resume."
        elif len(labels) == 1:
            return f"This resume best matches the '{labels[0]}' category with {probs[labels[0]]*100:.2f}% confidence."
        else:
            primary = max(probs.items(), key=lambda x: x[1])
            return f"This resume matches multiple categories. Primary match: '{primary[0]}' ({primary[1]*100:.2f}%), " \
                   f"also suitable for: {', '.join([l for l in labels if l != primary[0]])}."


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], 
                         save_path: str = None):
    from sklearn.metrics import multilabel_confusion_matrix
    
    cm = multilabel_confusion_matrix(y_true, y_pred)
    
    fig, axes = plt.subplots(5, 5, figsize=(20, 20))
    axes = axes.ravel()
    
    for i, (label, matrix) in enumerate(zip(labels, cm)):
        if i < len(axes):
            sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{label}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
    
    for i in range(len(labels), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    print("Explainability module loaded successfully")
