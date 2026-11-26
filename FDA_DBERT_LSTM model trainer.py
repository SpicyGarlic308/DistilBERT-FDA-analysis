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
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, Embedding
from sklearn.model_selection import train_test_split

# verify tensorflow versions are up to date or at least usable
print("TF Version: ", tf.__version__)
print("Eager mode: ", tf.executing_eagerly())
print("TF Hub version: ", hub.__version__)
print('Transformers version:', transformers.__version__)

#######################################
# helper funtions
#######################################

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

# open up file and set up label encoder
csv_path = r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\train_set.csv"
le = LabelEncoder()
out_dir = Path("C:/Users/hunte/Webscrapers/FDA_DistilBERT project")
out_dir.mkdir(parents=True, exist_ok=True)

# preprocess data
# convert dates, set labels for recall_cat, and normalize the text data in reason_for_recall
# reduce dimensions to save space
unform_data = pd.read_csv(csv_path).dropna(subset= ['termination_date'])
unform_data['termination_date'] = unform_data.termination_date.astype(int)
date_columns = ['termination_date', 'report_date', 'recall_initiation_date', 'center_classification_date']
columns_to_keep = ['termination_date', 'report_date', 'recall_initiation_date', 'center_classification_date', 'reason_for_recall', 'recall_cat', 'recalling_firm', 'classification', 'voluntary_mandated', 'status']

pd.concat(
    [pd.to_datetime(unform_data[c].astype("Int64").astype(str), format="%Y%m%d", errors="coerce") for c in date_columns],
    axis=1,
)

class_targets = sorted(unform_data.recall_cat.unique())
unform_data['recall_cat'] = le.fit_transform(unform_data.recall_cat)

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
(out_dir / "LSTMtokenizer.json").write_text(t.to_json(), encoding="utf-8")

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
model.save(r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\LSTM Model.keras")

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

model_confusion_matrix.to_csv(r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\LSTMConfusionMatrix.csv")
model_class_to_save.to_csv(r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\LSTMClassificationSummary.csv")

print(model_class_report)
print(model_confusion_matrix)

################################################################################
## BERT model set up, training, and implementation here
################################################################################

trainX, testX, trainY, testY = train_test_split(X, Y, random_state = 42, test_size = 0.3)
EPOCHS = 15
BATCH_SIZE = 16
NUM_CLASSES = len(classes)

tokenizer = transformers.DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

tr_ids, tr_mask = encode(trainX)
val_ids, val_mask = encode(testX)
te_ids, te_mask = encode(list(testX))

# DistilBERT takes input_ids and attention_mask only (no segment ids)
inp_ids = tf.keras.layers.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32", name="input_ids")
inp_mask = tf.keras.layers.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32", name="attention_mask")

distil = transformers.TFDistilBertModel.from_pretrained("distilbert-base-uncased")
hidden = distil(input_ids=inp_ids, attention_mask=inp_mask).last_hidden_state
cls_token = hidden[:, 0, :]  # DistilBERT has no pooler output, so use the first token

x = tf.keras.layers.Dense(256, activation="relu")(cls_token)
x = tf.keras.layers.Dropout(0.25)(x)
output = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

DBERTmodel = tf.keras.Model(inputs=[inp_ids, inp_mask], outputs=output)
DBERTmodel.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

DBERTmodel.fit(
    [tr_ids, tr_mask], trainY,
    validation_data=([val_ids, val_mask], testY),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[es],
    shuffle=True,
    verbose=1,
)

# evaluate accuracy, classification, and confusion matirx
probs = DBERTmodel.predict([te_ids, te_mask])
y_pred = probs.argmax(axis=1) # create y pred in order to do the classification summary and confusion matrix

DBERTmodel_class_report = classification_report(testY, y_pred,
                                           labels=range(len(class_targets)), # use target class as classes was overwritten befor to pad the sequences
                                           target_names=class_targets,
                                           zero_division=0
                                           )

DBERTmodel_class_to_save = pd.DataFrame(classification_report(testY, y_pred,
                                           labels=range(len(class_targets)), 
                                           target_names=class_targets,
                                           zero_division=0,
                                           output_dict = True
                                           )).T
DBERTmodel_confusion_matrix = pd.DataFrame(confusion_matrix(testY, y_pred,
                                                           labels=range(len(class_targets))),
                                                           index=class_targets, columns=class_targets
                                                           )

DBERTmodel_confusion_matrix.to_csv(r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\DBERTConfusionMatrix.csv")
DBERTmodel_class_to_save.to_csv(r"C:\Users\hunte\Webscrapers\FDA_DistilBERT project\DBERTClassificationSummary.csv")

# save the model
DBERTmodel.save_weights(out_dir / "recalls.weights.h5")
tokenizer.save_pretrained(out_dir)
distil.save_pretrained(out_dir / "backbone")   # optional: lets you rebuild offline
Path(out_dir / "classes.json").write_text(json.dumps(class_targets))

###############################################################################
## Apply both models here to the full set and compare the outputs of both to each other
###############################################################################

# open up file
predict_full_file = pd.read_csv(out_dir / "full_set.csv").dropna(subset = 'reason_for_recall')

# preprocess data for model to test for lstm
predict_full_file['cleaned_text'] = t.fit_on_texts(normalize_corpus(predict_full_file.reason_for_recall))
predict_full_file['cleaned_text'] = t.texts_to_sequences(predict_full_file.cleaned_text)
predict_full_file['cleaned_text'] = sequence.pad_sequences(predict_full_file.cleaned_text)

# run both models on the full file to predict recall category
predict_full_file['lstm_predicted_cat'] = model.predict(predict_full_file.cleaned_text)
predict_full_file['BERT_predicted_cat'] = DBERTmodel.predict(predict_full_file.reason_for_recall)

# save for later analysis 
predict_full_file.to_csv(out_dir / "prediction file.csv")