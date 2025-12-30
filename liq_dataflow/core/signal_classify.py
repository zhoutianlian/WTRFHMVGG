import pandas as pd


def classify_signal(df):
    """
    Classify Signal
    :param df:
    :return:
    """
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])

    def func(x):
        if x['signal_l1'] == 1:
            if x['signal_l2'] == -1:
                return 'BullVanish'
            elif x['signal_l2'] == 1:
                return 'BullVanishReverse'
            else:
                if x['is_strengthen'] == 1:
                    return 'BullStrengthen'
                if x['is_keep'] == 1:
                    return 'BullKeep'
                return 'Bull'
        elif x['signal_l1'] == -1:
            if x['signal_l2'] == 1:
                return 'BearVanish'
            elif x['signal_l2'] == -1:
                return 'BearVanishReverse'
            else:
                if x['is_strengthen'] == 1:
                    return 'BearStrengthen'
                if x['is_keep'] == 1:
                    return 'BearKeep'
                return 'Bear'

        return 'Congestion'

    df['signal_class'] = df.apply(func, axis=1)

    return df

# Usage
# df = classify_signal(df)
