import time
from functools import wraps

def retry(max_retries=3, delay=2):
    """
    Retry decorator for handling transient failures.
    :param max_retries: Maximum number of retries.
    :param delay: Delay between retries in seconds.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            while retries < max_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    retries += 1
                    if retries == max_retries:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator