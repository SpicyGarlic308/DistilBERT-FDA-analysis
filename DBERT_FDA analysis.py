# Make sure to put your own save location in!!!
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
import tensorflow_hub as hub
import transformers
import contractions
import numpy as np
import tqdm
import re
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing import sequence

from sklearn.model_selection import train_test_split

print("TF Version: ", tf.__version__)
print("Eager mode: ", tf.executing_eagerly())
print("TF Hub version: ", hub.__version__)
print('Transformers version:', transformers.__version__)

#pre-process into BERT acceptable data
def create_bert_input_features(tokenizer, docs, max_seq_length):
    
    all_ids, all_masks, all_segments= [], [], []
    for doc in tqdm.tqdm(docs, desc="Converting docs to features"):
        
        tokens = tokenizer.tokenize(doc)
        
        if len(tokens) > max_seq_length-2:
            tokens = tokens[0 : (max_seq_length-2)]
        tokens = ['[CLS]'] + tokens + ['[SEP]']
        ids = tokenizer.convert_tokens_to_ids(tokens)
        masks = [1] * len(ids) # [1,1,1.....] # ones for all tokens
        
        # Zero-pad up to the sequence length.
        while len(ids) < max_seq_length:
            ids.append(0)
            masks.append(0)
            
        segments = [0] * max_seq_length # [0,0,0...] # 500 zeros
        all_ids.append(ids)
        all_masks.append(masks)
        all_segments.append(segments)
        
    encoded = np.array([all_ids, all_masks, all_segments])
    
    return encoded

csv_path = r"your_save_location\train_set.csv"
t = Tokenizer(oov_token='<UNK>')
le = LabelEncoder()
EPOCHS = 5
BATCH_SIZE = 16
EMBED_SIZE = 250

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

unform_data['recall_cat'] = le.fit_transform(unform_data.recall_cat)

form_data = unform_data[columns_to_keep]
del unform_data

X = form_data.reason_for_recall
Y = form_data.recall_cat

trainX, testX, trainY, testY = train_test_split(X, Y, random_state = 42, test_size = 0.3)

max_sequence_len = 128 # allows BERT to work since max length is 512

# set up early stop
es = tf.keras.callbacks.EarlyStopping(monitor = 'val_loss',
                                      patience = 2,
                                      restore_best_weights = True,
                                      verbose = 1
                                      )

#########################
# start making BERT model
BERT_tokenizer = transformers.BertTokenizer.from_pretrained('bert-base-uncased')

# BERT architechure
inp_id = tf.keras.layers.Input(shape = (max_sequence_len), dtype='int32', name = 'bert_input_ids')
inp_mask = tf.keras.layers.Input(shape = (max_sequence_len), dtype = 'int32', name = 'bert_input_mask')
inp_segment = tf.keras.layers.Input(shape = (max_sequence_len), dtype = 'int32', name = 'bert_segment_ids')
inputs = [inp_id, inp_mask, inp_segment]

hidden_state = transformers.TFBertModel.from_pretrained('bert-base-uncased')(inputs)
pooled_output = hidden_state[1]

dense1 = tf.keras.layers.Dense(256, activation = 'relu')(pooled_output)
drop1 = tf.keras.layers.Dropout(0.25)(dense1)
dense2 = tf.keras.layers.Dense(256, activation = 'relu')(drop1)
drop2 = tf.keras.layers.Dropout(0.25)(dense2)

output = tf.keras.layers.Dense(1, activation = 'sigmoid')(drop2)

BERT_model = tf.keras.Model(inputs = inputs, outputs = output)
BERT_model.compile(optimizer = tf.optimizers.Adam(learning_rate = 2e-5,
                                                  epsilon = 1e-08),
                                                  loss = 'sparse_categorical_crossentropy', metrics = ['accuracy']
                                                  )

BERT_model.summary()

train_features_ids, train_features_masks, train_features_segments = create_bert_input_features(BERT_tokenizer,
                                                                                               trainX,
                                                                                               max_seq_length = max_sequence_len
                                                                                               )
test_features_ids, test_features_masks, test_features_segments = create_bert_input_features(BERT_tokenizer,
                                                                                            testX,
                                                                                            max_seq_length = max_sequence_len
                                                                                            )

BERT_model.fit([train_features_ids,
                train_features_masks,
                train_features_segments], trainY,
                validation_data= ([test_features_ids,
                                   test_features_masks,
                                   test_features_segments], testY),
                epochs = EPOCHS,
                batch_size = 5,
                callbacks = [es],
                shuffle = True,
                verbose = 1
                )

# evaluate model for accuracy
predictions = [1 if pr > 0.5 else 0 for pr in BERT_model.predict([test_features_ids,
                                                             test_features_masks,
                                                             test_features_segments], verbose = 0).ravel()]
print("Accuracy: %.2f%%" % (accuracy_score(testY, predictions) * 100))
print(classification_report(testY, predictions))
pd.DataFrame(confusion_matrix(testY, predictions))
