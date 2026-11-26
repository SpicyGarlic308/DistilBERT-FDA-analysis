# Put your own save location in!!
# Pulls the data from the fda website
import requests
import json
import pandas as pd

url = 'https://api.fda.gov/drug/enforcement.json?limit=1000'

# columns_to_keep = ['status', 'classification','product_type','event_id','recalling_firm','voluntary_mandated',	'recall_number','product_description','product_quantity','reason_for_recall','recall_initiation_date','center_classification_date', 'termination_date','report_date','code_info','openfda.brand_name','openfda.manufacturer_name', 'openfda.product_type']

r = requests.get(url)
data = r.json()
unform_df = json.dumps(data['results'])
df = json.loads(unform_df)
df = pd.DataFrame.from_dict(pd.json_normalize(df), orient='columns')
# df = df[columns_to_keep]
train_df = df.sample(250, random_state = 42) # make train dataset to put your own categories in later from a random selection of 250 entries

train_df.to_csv(r'your save location\train_set.csv', index = False)
df.to_csv(r'your save location\full_set.csv', index = False)
