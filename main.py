import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import os

def load_model_and_tokenizer(model_path, tokenizer_name='bert-base-uncased'):
    model = BertForSequenceClassification.from_pretrained(model_path, from_tf=True)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    return model, tokenizer

def prepare_test_data(file_path):
    df = pd.read_csv(file_path)
    df['combined_text'] = df['title'] + " " + df['text']
    return df[['ID', 'combined_text']]

def tokenize_data(texts, tokenizer):
    encodings = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return TensorDataset(encodings['input_ids'], encodings['attention_mask'])

def predict(model, tokenizer, data_loader, device):
    model.to(device)
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Predicting"):
            input_ids, attention_mask = [b.to(device) for b in batch]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            preds.extend(batch_preds)
    return preds

def run_prediction_pipeline():
    test_path = "./test_dataset/Hazards_UNLABELLED_TEST.csv"
    model_path = "./saved_models/hazard-type"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_path)

    # Load and prepare data
    test_df = prepare_test_data(test_path)
    dataset = tokenize_data(list(test_df['combined_text']), tokenizer)
    data_loader = DataLoader(dataset, batch_size=16)

    # Dummy label encoder (replace with actual if available)
    hazard_classes = ['allergens', 'biological', 'chemical', 'food additives and flavourings',
                      'foreign bodies', 'fraud', 'migration', 'organoleptic aspects',
                      'other hazard', 'packaging defect']
    encoder = LabelEncoder()
    encoder.fit(hazard_classes)

    # Predict
    predictions = predict(model, tokenizer, data_loader, device)
    labels = encoder.inverse_transform(predictions)

    # Save predictions
    pred_df = pd.DataFrame({
        'ID': test_df['ID'],
        'hazard': labels
    })
    pred_df.to_csv("pred.csv", index=False)
    print("Prediction saved to pred.csv")

if __name__ == "__main__":
    run_prediction_pipeline()
