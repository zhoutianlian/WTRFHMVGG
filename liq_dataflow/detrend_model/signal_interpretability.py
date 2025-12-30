import numpy as np
import pandas as pd


def check_fll_fsl(df, col1, col2):
    df = df.copy()
    conditions = [
        (df[col1] < 0.15) & (df[col2] < 0.15),  # Both < 0.15
        (df[col1] > 0.85) & (df[col2] > 0.85)  # Both > 0.85
    ]
    choices = ['weak', 'strong']
    # Add the interpretability column
    df['interpretability_fll_fsl'] = np.select(conditions, choices, default='normal')
    return df


def check_price_variation(df, col='var_p_signal'):
    df = df.copy()
    if col not in df.columns:
        df[col] = None
    for i in range(len(df)-1, -1, -1):
        if pd.isna(df.loc[i, col]):
            if df.loc[i, 'signal'] == 0:
                df.loc[i, col] = 0
            elif df.loc[i, 'signal'] == 1:
                arr_p = list()
                for j in range(i - 1, -1, -1):
                    if df.loc[j, 'signal'] == 1:
                        arr_p.append(df.loc[j, 'price'])
                    else:
                        break
                    df.loc[i, col] = df.loc[i, 'price'] - min(arr_p)
            else:
                arr_p = list()
                for j in range(i - 1, -1, -1):
                    if df.loc[j, 'signal'] == -1:
                        arr_p.append(df.loc[j, 'price'])
                    else:
                        break
                    df.loc[i, col] = max(arr_p) - df.loc[i, 'price']
        else:
            break
    return df




