# Put your own save location in!!!
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import json

# Example usage
save_path = Path("your/save/path/for/analysis/here") # this is the file location to save your analysis at.
save_path.mkdir(parents= True, exist_ok= True)

out_dir = Path("your/path/to/open/csv/file/here") # this is for the csv file to analyze and column mapping
out_dir.mkdir(parents= True, exist_ok= True)

largest_company = 12

# dimension reduction
columns_to_drop = [
    'Unnamed: 0',
    'event_id',
    'address_1',
    'address_2',
    'postal_code',
    'openfda.application_number',
    'openfda.brand_name',
    'openfda.generic_name',
    'openfda.manufacturer_name',
    'openfda.product_ndc',
    'openfda.product_type',
    'openfda.route',
    'openfda.substance_name',
    'openfda.rxcui',
    'openfda.spl_id',
    'openfda.spl_set_id',
    'openfda.package_ndc',
    'openfda.unii',
    'openfda.upc',
    'openfda.nui',
    'openfda.pharm_class_moa',
    'openfda.pharm_class_epc',
    'openfda.pharm_class_cs',
    'openfda.pharm_class_pe'
]
data = pd.read_csv(out_dir / "prediction file.csv").drop(columns = columns_to_drop)
data['termination_date'].fillna(0, inplace = True)

with open(out_dir / "model_functions" / "col_mapping.json", 'r') as file:
    class_dict = json.load(file)
reverse = {i: name for name, i in class_dict.items()}
data["DBERT_predicted_cat"] = [reverse[c] for c in data["DBERT_predicted_cat"]]
data["lstm_predicted_cat"] = [reverse[c] for c in data["lstm_predicted_cat"]]

class_list = list(reverse.values())
class_list_len = len(class_list)
date_columns = [
                'recall_initiation_date',
                'center_classification_date',
                'termination_date',
                'report_date'
                ]

# convert dates to datetimes
data[date_columns] = data[date_columns].apply(pd.to_datetime, format = '%Y%m%d', errors = 'coerce')

######################################
# analysis for all of the date variables

data['time_to_complete'] =  data.termination_date - data.recall_initiation_date 
data['time_to_begin'] =  data.report_date - data.recall_initiation_date
data['total_time'] = data.time_to_complete + data.time_to_begin

company_time_to_complete = pd.DataFrame(data.groupby('recalling_firm')['time_to_complete'].mean().dt.days.nlargest(largest_company))
company_time_to_begin = pd.DataFrame(data.groupby('recalling_firm')['time_to_begin'].mean().dt.days.nlargest(largest_company))
company_time_total = pd.DataFrame(data.groupby('recalling_firm')['total_time'].mean().dt.days.nlargest(largest_company))

ax1 = company_time_to_complete.plot.bar(width=0.7, rot=20, title="Average recall time to completion",
                     xlabel="Company", ylabel="Average time to completion in days")
ax2 = company_time_to_begin.plot.bar(width=0.7, rot=20, title="Average recall time to begin recall",
                     xlabel="Company", ylabel="Average time to begin in days")
ax3 = company_time_total.plot.bar(width=0.7, rot=20, title="Average total recall time",
                     xlabel="Company", ylabel="Average total recall time in days")
plt.setp(ax1.get_xticklabels(), ha="right", rotation_mode="anchor")
plt.setp(ax2.get_xticklabels(), ha="right", rotation_mode="anchor")
plt.setp(ax3.get_xticklabels(), ha="right", rotation_mode="anchor")
plt.tight_layout()
# plt.show()

print(data.info())

#######################################
# Total recall count by company

LSTMcompany_recall_count = pd.DataFrame(data.groupby('recalling_firm')['lstm_predicted_cat'].count().nlargest(largest_company))
DBERTcompany_recall_count = pd.DataFrame(data.groupby('recalling_firm')['DBERT_predicted_cat'].count().nlargest(largest_company))


######################################
# for the 10 largest offenders, break it down by recall reason
# use distilbert as this project is comparing LSTM v. DBERT

company_offender_list = DBERTcompany_recall_count.index.tolist()
company_offender_df = data[data.recalling_firm.isin(company_offender_list)]

offender_recall_cats_count = company_offender_df.groupby(['recalling_firm', 'DBERT_predicted_cat']).size().unstack(fill_value=0)

ax6 = offender_recall_cats_count.plot.bar(width=0.7, rot=25, title= f"Top {largest_company} companies by recall cat count",
                     xlabel="Company", ylabel="Total count")
ax6.legend(title="Recall category", loc="upper right")
plt.setp(ax6.get_xticklabels(), ha="right", rotation_mode="anchor")
plt.tight_layout()
# plt.show()

#######################################
# table counts for each recall category
lstm_count = data.groupby('lstm_predicted_cat').count().recalling_firm.nlargest(largest_company)
dbert_count = data.groupby('DBERT_predicted_cat').count().recalling_firm.nlargest(largest_company)
lstm_count.to_csv(out_dir / 'lstm_cat_count.csv')
dbert_count.to_csv(out_dir / 'dbert_cat_count.csv')

# print(lstm_count, dbert_count)

#######################################
# bar graph visual for counts.
counts = pd.DataFrame({
    "DistilBERT": data.groupby('DBERT_predicted_cat').size(),
    "LSTM": data.groupby('lstm_predicted_cat').size(),
}).reindex(class_list, fill_value=0)

ax7 = counts.plot.bar(width=0.7, rot=45, title="LSTM v. DistilBERT category counts",
                     xlabel="category reason", ylabel="Count")
ax7.legend(title="Dataset", loc="upper right")
plt.setp(ax7.get_xticklabels(), ha="right", rotation_mode="anchor")
plt.tight_layout()
plt.savefig(save_path / 'count bar graph.png', dpi = 300, bbox_inches= 'tight')
# plt.show()

#######################################
# determine how many companies were voluntary mandated
mandated_how = data.groupby('voluntary_mandated').size()
ax8 = mandated_how.plot.bar(width=0.7, rot=45, title="Total voluntary count",
                     xlabel="Mandated how?", ylabel="Count")

# Save all plots to analysis folder
[ax.figure.savefig(save_path / f"ax{i}.png", dpi=300, bbox_inches="tight")
 for i, ax in enumerate([ax1, ax2, ax3, ax6, ax7, ax8], start=1)]
