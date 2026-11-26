# put your own save location in!!!!
import pandas as pd
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
import tensorflow_hub as hub
import transformers
import contractions
import numpy as np
import tqdm
import re
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, Embedding

MAX_SEQUENCE_LENGTH = 64
out_dir = Path("your save location")
out_dir.mkdir(parents=True, exist_ok=True)

# helper functions to normalize corpus
def normalize_document(doc):
    doc = doc.translate(doc.maketrans("\n\t\r", "   "))
    doc = doc.lower()
    doc = contractions.fix(doc)
    # lower case and remove special characters\whitespaces
    doc = re.sub(r'[^a-zA-Z\s]', ' ', doc, re.I|re.A)
    doc = re.sub(' +', ' ', doc)
    doc = doc.strip()  

    return doc

def normalize_corpus(docs):
    norm_docs = []
    for doc in tqdm.tqdm(docs):
        norm_doc = normalize_document(doc)
        norm_docs.append(norm_doc)

    return norm_docs

# copy model from initially trained model to put in here to load locally
def build_DBERT_model(
        num_classes, max_len=MAX_SEQUENCE_LENGTH, backbone="distilbert-base-uncased", lr=3e-5
        ):
    inp_ids = tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="input_ids")
    inp_mask = tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="attention_mask")

    distil = transformers.TFDistilBertModel.from_pretrained(str(backbone))
    hidden = distil(input_ids=inp_ids, attention_mask=inp_mask).last_hidden_state
    cls_token = hidden[:, 0, :]

    x = tf.keras.layers.Dense(256, activation="relu")(cls_token)
    x = tf.keras.layers.Dropout(0.25)(x)
    output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=[inp_ids, inp_mask], outputs=output, name="distilbert_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def encode(texts):
    # decode any bytes to str, then tokenize the whole list in one call
    clean = [t.decode("utf-8", errors="replace") if isinstance(t, bytes) else str(t) for t in texts]
    enc = tokenizer(
        clean,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="np",
    )
    return enc["input_ids"], enc["attention_mask"]

data = pd.read_csv(out_dir / 'full_set.csv').dropna(subset= 'reason_for_recall')

###
# load Dbert model
###
classes = json.loads((out_dir / "classes.json").read_text())
tokenizer = transformers.DistilBertTokenizerFast.from_pretrained(out_dir)
DBERTmodel = build_DBERT_model(num_classes= len(classes), backbone= out_dir / "backbone")
DBERTmodel.load_weights(out_dir / "recalls.weights.h5")

###
# load lstm model
###
LSTMmodel = keras.models.load_model(out_dir / "LSTM Model.keras")  
LSTM_tok = tokenizer_from_json((out_dir / "LSTMtokenizer.json").read_text())
classes = json.loads((out_dir / "classes.json").read_text())

X_new = sequence.pad_sequences(LSTM_tok.texts_to_sequences(data.reason_for_recall), maxlen=64, padding="post")
preds = [classes[i] for i in LSTMmodel.predict(X_new).argmax(axis=1)]
data['LSTM_prediction'] = preds

te_ids, te_mask = encode(list(data.reason_for_recall))
DBERT_preds = [classes[i] for i in DBERTmodel.predict([te_ids, te_mask]).argmax(axis = 1)]
data['DBERT_prediction'] = DBERT_preds

data.to_csv(out_dir / "predicted_output.csv")
