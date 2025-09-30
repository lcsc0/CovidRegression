import pandas as pd
import numpy as np

# Load the dataset (replace 'your_dataset.csv' with your file path)
df = pd.read_csv('Covid Data.csv')
df = df.drop(columns='CLASIFFICATION_FINAL')

df['DATE_DIED'] = df['DATE_DIED'].apply(lambda x: 0 if x == '9999-99-99' else 1)
df = df.rename(columns={'DATE_DIED': 'DEATH'})

df = df.drop(columns=['MEDICAL_UNIT', 'PATIENT_TYPE'])

df = df.replace([97, 99], np.nan)


df['INTUBED'] = df['INTUBED'].fillna(-1)
df['ICU'] = df['ICU'].fillna(-1)

df.loc[df['SEX'] == 2, 'PREGNANT'] = 2
df.loc[(df['SEX'] == 1) & (df['PREGNANT'].isna()), 'PREGNANT'] = 2

print(df.isna().sum())

df = df.dropna(subset=['PNEUMONIA', 'AGE'])

df.to_csv('Covid_Data_Cleaned.csv', index=False)



