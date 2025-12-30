
def smooth_outlier(df, col, col_new):
    """
    remove outliers
    maximum outlier can be 4 IQR
    if values are out of 3 IQR, replace them with maximum 4 IQR
    :param df:
    :param col:
    :param col_new:
    :return:
    """
    df = df.copy()
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    v_max = df[col].max()
    IQR = Q3 - Q1
    upper_bound = Q3 + 3 * IQR
    def func(x):
        if x > upper_bound:
            x = Q3 + 4*IQR*(x - Q3)/(v_max - Q3)
        return x
    df[col_new] = df[col].apply(func)
    df[col_new] = df[col_new].interpolate(method='linear')
    return df

# Usage
# df_normal = smooth_outlier(df_lld_p, 'futures_long_liquidations', 'fll_normal')
# df_normal = smooth_outlier(df_normal, 'futures_short_liquidations', 'fsl_normal')