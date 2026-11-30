import sys
import pandas as pd
data = pd.read_csv(sys.argv[1])
pd.set_option('display.max_columns', None)
data.head()