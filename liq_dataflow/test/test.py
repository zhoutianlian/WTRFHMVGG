from datetime import datetime

from liq_dataflow.utils.time import cal_hour_diff

if __name__ == '__main__':
    # Define two timestamps
    time1 = datetime(2023, 10, 10, 10, 0, 0)  # 2023-10-10 10:00:00
    time2 = datetime(2023, 10, 10, 14, 0, 0)  # 2023-10-10 14:30:00
    print(cal_hour_diff(time1, time2))
