import pandas as pd

# Load the dataset (replace 'your_dataset.csv' with your file path)
df = pd.read_csv('Covid Data.csv')

# Find the shape of the dataset
print("Shape of the dataset:", df.shape)

# Display the first few rows
print("\nHead of the dataset:")
print(df.head())

# Display the column names
print("\nColumn names:")
print(df.columns.tolist())

# Display basic statistics
print("\nBasic statistics:")
print(df.describe(include='all'))
