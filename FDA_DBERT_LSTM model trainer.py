import pandas as pd
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
import tensorflow as tf
import tensorflow_hub as hub
import transformers
from transformers import TFDistilBertModel
import contractions
import numpy as np
import tqdm
import re
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, Embedding
from sklearn.model_selection import train_test_split
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import copy
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# verify tensorflow versions are up to date or at least usable
print("TF Version: ", tf.__version__)
print("Eager mode: ", tf.executing_eagerly())
print("TF Hub version: ", hub.__version__)
print('Transformers version:', transformers.__version__)
print('Keras version:', keras.__version__)


#######################################
# helper funtions
#######################################

# helper functions to normalize corpus
def normalize_document(doc):
    if pd.isna(doc):
        return ""
    doc = str(doc).translate(str.maketrans("\n\t\r", "   ")).lower()
    doc = contractions.fix(doc)
    doc = re.sub(r'[^a-zA-Z\s]', ' ', doc, flags=re.A)
    return re.sub(' +', ' ', doc).strip()

def normalize_corpus(docs):
    return [normalize_document(doc) for doc in tqdm.tqdm(docs)]

def encode(texts):
    # decode any bytes to str, then tokenize the whole list in one call
    clean = [t.decode("utf-8", errors="replace") if isinstance(t, bytes) else str(t) for t in texts]
    enc = tokenizer(
        clean,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]

class DBertClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.distil = AutoModel.from_pretrained("distilbert-base-uncased")
        dim = self.distil.config.hidden_size          # 768
        self.head = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        hidden = self.distil(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(hidden[:, 0, :])             # logits: no softmax here

def make_loader(ids, mask, y, shuffle):
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    return DataLoader(TensorDataset(ids, mask, y), batch_size=BATCH_SIZE, shuffle=shuffle)


def predict_logits(model, dl):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(i.to(device), m.to(device)).cpu() for i, m, _ in dl])

# open up file and set up label encoder
csv_path = Path("your/path/to csv/file/here") # where the training set is saved at
le = LabelEncoder()
model_report_dir = Path("your/path/here/model_reports") # where to save accuracy info for models
model_report_dir.mkdir(parents=True, exist_ok=True)
save_dir = Path("your/path/here/model_functions") # where to save tokenizer and other model parameters
save_dir.mkdir(parents= True, exist_ok= True)

# preprocess data
# convert dates, set labels for recall_cat, and normalize the text data in reason_for_recall
# reduce dimensions to save space
unform_data = pd.read_csv(csv_path / 'train_set.csv').dropna(subset= ['termination_date'])
unform_data['termination_date'] = unform_data.termination_date.astype(int)
date_columns = ['termination_date', 'report_date', 'recall_initiation_date', 'center_classification_date']
columns_to_keep = ['termination_date', 'report_date', 'recall_initiation_date', 'center_classification_date', 'reason_for_recall', 'recall_cat', 'recalling_firm', 'classification', 'voluntary_mandated', 'status']

pd.concat(
    [pd.to_datetime(unform_data[c].astype("Int64").astype(str), format="%Y%m%d", errors="coerce") for c in date_columns],
    axis=1,
)

class_targets = sorted(unform_data.recall_cat.unique())
unform_data['recall_cat'] = le.fit_transform(unform_data.recall_cat)

mapping = {name: i for i, name in enumerate(le.classes_.tolist())}
with open(save_dir / "col_mapping.json", "w") as f:
    json.dump(mapping, f)

# uncomment to verify classes is a list and what type of variable it is.
# print(classes, type(classes))

form_data = unform_data[columns_to_keep]
del unform_data

X = form_data.reason_for_recall
# X = form_data['reason_for_recall', 'classification']
Y = form_data.recall_cat

trainX, testX, trainY, testY = train_test_split(X, Y, random_state = 42, test_size = 0.3)

trainX['clean_reason'] = normalize_corpus(trainX.values)
testX['clean_reason'] = normalize_corpus(testX.values)

t = Tokenizer(oov_token='<UNK>')
t.fit_on_texts(trainX)
t.word_index['<PAD>'] = 0
(save_dir / "LSTMtokenizer.json").write_text(t.to_json(), encoding="utf-8")

VOCAB_SIZE = len(t.word_index)
classes = sorted(set(Y))

train_sequences = t.texts_to_sequences(trainX['clean_reason'])
test_sequences = t.texts_to_sequences(testX['clean_reason'])

MAX_SEQUENCE_LENGTH = 64
# MAX_SEQUENCE_LENGTH = 500
max_sequence_len = 350

trainX = sequence.pad_sequences(train_sequences, maxlen=MAX_SEQUENCE_LENGTH, padding = 'post')
testX = sequence.pad_sequences(test_sequences, maxlen=MAX_SEQUENCE_LENGTH, padding = 'post')
EPOCHS = 15
BATCH_SIZE = 16
EMBED_SIZE = 250
LSTM_DIM = 128

model = keras.Sequential([
    layers.Embedding(10000, 128, mask_zero=True),
    layers.Bidirectional(layers.LSTM(64)),
    layers.Dropout(0.3),
    layers.Dense(len(classes), activation="softmax"),
])

model.compile(loss = 'sparse_categorical_crossentropy',
                   optimizer = 'adam',
                   metrics = ['accuracy']
                  )

model.summary()

# early stopping so model does not go forever/lose accuracy. moniter can be different values or a list of values
es = tf.keras.callbacks.EarlyStopping(monitor= 'accuracy', 
                                      patience=2,
                                      restore_best_weights=True,
                                      verbose=1)

# Fit the CNN model
model.fit(trainX, trainY, 
          validation_split=0.15,
          epochs=EPOCHS, 
          batch_size=BATCH_SIZE,
          callbacks=[es], 
          verbose=1)

# save model 
model.save(save_dir / "LSTM Model.keras")

probs = model.predict(testX)
y_pred = probs.argmax(axis=1) # create y pred in order to do the classification summary and confusion matrix

model_class_report = classification_report(testY, y_pred,
                                           labels=range(len(class_targets)), # use target class as classes was overwritten befor to pad the sequences
                                           target_names=class_targets,
                                           zero_division=0
                                           )

model_class_to_save = pd.DataFrame(classification_report(testY, y_pred,
                                           labels=range(len(class_targets)), 
                                           target_names=class_targets,
                                           zero_division=0,
                                           output_dict = True
                                           )).T
model_confusion_matrix = pd.DataFrame(confusion_matrix(testY, y_pred, labels=range(len(class_targets))), index=class_targets, columns=class_targets)

model_confusion_matrix.to_csv(model_report_dir / "LSTMConfusionMatrix.csv")
model_class_to_save.to_csv(model_report_dir / "LSTMClassificationSummary.csv")

print(model_class_report)
print(model_confusion_matrix)

################################################################################
## BERT model set up, training, and implementation here
################################################################################

device = "cuda" if torch.cuda.is_available() else "cpu"

trainX, testX, trainY, testY = train_test_split(X, Y, random_state = 42, test_size = 0.3)
EPOCHS = 15
BATCH_SIZE = 16
NUM_CLASSES = len(classes)
PATIENCE = 3 

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

tr_ids, tr_mask = encode(trainX)
val_ids, val_mask = encode(testX)
te_ids, te_mask = encode(list(testX))

DBERTmodel = DBertClassifier(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()                     # = sparse_categorical_crossentropy on logits
optimizer = torch.optim.Adam(DBERTmodel.parameters(), lr=3e-5)

train_dl = make_loader(tr_ids, tr_mask, trainY, shuffle=True)
val_dl = make_loader(val_ids, val_mask, testY, shuffle=False)
val_y = torch.as_tensor(np.asarray(testY), dtype=torch.long)

best_loss, best_state, wait = float("inf"), None, 0
for epoch in range(EPOCHS):
    DBERTmodel.train()
    total = 0.0
    for ids, mask, y in train_dl:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        loss = criterion(DBERTmodel(ids, mask), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)

    val_logits = predict_logits(DBERTmodel, val_dl)
    val_loss = criterion(val_logits, val_y).item()
    val_acc = (val_logits.argmax(-1) == val_y).float().mean().item()
    print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / len(train_dl.dataset):.4f}  "
          f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

    if val_loss < best_loss:                          # early stopping, restore best weights
        best_loss, wait = val_loss, 0
        best_state = copy.deepcopy(DBERTmodel.state_dict())
    else:
        wait += 1
        if wait >= PATIENCE:
            print("early stopping")
            break

DBERTmodel.load_state_dict(best_state)

# evaluate accuracy, classification report, and confusion matrix
te_dl = make_loader(te_ids, te_mask, testY, shuffle=False)
probs = torch.softmax(predict_logits(DBERTmodel, te_dl), dim=-1).numpy()
y_pred = probs.argmax(axis=1)

# everything below is unchanged from your Keras version
DBERTmodel_class_report = classification_report(testY, y_pred,
                                                labels=range(len(class_targets)),
                                                target_names=class_targets,
                                                zero_division=0)

DBERTmodel_class_to_save = pd.DataFrame(classification_report(testY, y_pred,
                                                              labels=range(len(class_targets)),
                                                              target_names=class_targets,
                                                              zero_division=0,
                                                              output_dict=True)).T

DBERTmodel_confusion_matrix = pd.DataFrame(confusion_matrix(testY, y_pred,
                                                            labels=range(len(class_targets))),
                                           index=class_targets, columns=class_targets)

DBERTmodel_confusion_matrix.to_csv(model_report_dir / "DBERTConfusionMatrix.csv")
DBERTmodel_class_to_save.to_csv(model_report_dir / "DBERTClassificationSummary.csv")


# Save the model
torch.save(DBERTmodel.state_dict(), save_dir / "dbert_clf.pt")
tokenizer.save_pretrained(save_dir / "tokenizer")
with open(save_dir / "meta.json", "w") as f:
    json.dump({"num_classes": NUM_CLASSES,
               "max_len": MAX_SEQUENCE_LENGTH,
               "class_targets": list(class_targets)}, f)

###############################################################################
## Apply both models here to the full set and compare the outputs of both to each other
###############################################################################

# open up file
predict_full_file = pd.read_csv(csv_path / "full_set.csv").dropna(subset = 'reason_for_recall')

# preprocess data for model to test for lstm
predict_full_file['cleaned_text'] = normalize_corpus(predict_full_file.reason_for_recall)
X_pred = sequence.pad_sequences(
    t.texts_to_sequences(predict_full_file.cleaned_text), maxlen = max_sequence_len
    )

# run both models on the full file to predict recall category
probs = model.predict(X_pred)
predict_full_file['lstm_predicted_cat'] = probs.argmax(axis = 1)


new_te_ids, new_te_mask = encode(list(predict_full_file.reason_for_recall))
dummy_y = [0 for _ in range(len(predict_full_file))]
new_te_dl = make_loader(new_te_ids, new_te_mask, dummy_y, shuffle=False)
probs = torch.softmax(predict_logits(DBERTmodel, new_te_dl), dim=-1).numpy()
y_pred = probs.argmax(axis=1)
predict_full_file['DBERT_predicted_cat'] = y_pred

# save for later analysis 
predict_full_file.to_csv(csv_path / "prediction file.csv")
