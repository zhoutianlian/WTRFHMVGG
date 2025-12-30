import datetime
import tenacity # Import the tenacity module itself
from tenacity import (
    retry,
    stop_after_attempt,  # Correct import
    wait_exponential,    # Correct import
    retry_if_exception_type, # Correct import
    # before_sleep_log
)

import logging # Use Python's standard logging
import time
import pandas as pd
import requests

from liq_dataflow.utils.config_loader import load_config
from pathlib import Path

from typing import Optional, Dict, Any
from urllib.parse import urlencode

from liq_dataflow.scheduler.retry import retry

# --- Helper function for tenacity to decide if an HTTPError should be retried ---
def is_retryable_http_error(exception: BaseException) -> bool:
    if not isinstance(exception, requests.exceptions.HTTPError):
        return False
    response = getattr(exception, 'response', None)
    if response is None:
        return False
    # Retry on 429 (Too Many Requests) and 5xx server errors
    return response.status_code == 429 or 500 <= response.status_code < 600


class GlassnodeClient:
    """
    A client to interact with the Glassnode API to fetch cryptocurrency data.
    Refer to Glassnode API docs: https://docs.glassnode.com/basic-api/endpoints/
    """
    def __init__(self, logger, config_path: Optional[Path] = None):
        self.logger = logger
        if config_path is None:
            self.current_dir = Path(__file__).resolve().parent
            config_path = self.current_dir / 'config.yaml'

        try:
            self.config = load_config(config_path)
            gn_config = self.config.get('glassnode')
            if not gn_config:
                raise ValueError("Missing 'glassnode' section in config file.")
            self.api_key = gn_config.get("api_key")
            self.base_url = gn_config.get("base_url")
            self.requests_per_minute_limit = gn_config.get("requests_per_minute", 10) # Default to free tier

            if not self.api_key:
                self.logger.log("Glassnode API key not found in config. Some endpoints may not work.")
            if not self.base_url:
                raise ValueError("Glassnode 'base_url' not found in config.")

        except (FileNotFoundError, ValueError) as e:
            self.logger.log(f"Failed to initialize GlassnodeClient due to config error: {e}")
            # Re-raise to prevent client instantiation with bad config
            # The calling script should handle this and exit
            raise

        self.params: Dict[str, Any] = {}
        self.last_request_time: float = 0
        self._endpoint: str = ""
        self.request_interval_seconds: float = 60.0 / self.requests_per_minute_limit

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @endpoint.setter
    def endpoint(self, value: str):
        if not isinstance(value, str):
            raise ValueError("endpoint must be a string.")
        self._endpoint = value.lstrip('/') # Ensure no leading slash

    def set_parameter(self, key: str, value: Any):
        self.params[key] = value

    def reset_parameters(self):
        self.params = {}

    def generate_request_url(self) -> str:
        if not self._endpoint:
            raise ValueError("Endpoint not set before generating URL.")
        url = f"{self.base_url.rstrip('/')}/{self._endpoint}"
        query_params = self.params.copy()
        if self.api_key : # Only add api_key if it's present (for non-authenticated endpoints)
            query_params['api_key'] = self.api_key

        if query_params:
            url += f"?{urlencode(query_params)}"
        return url

    @tenacity.retry(  # Pass them as positional arguments
        stop=stop_after_attempt(5),  # to the retry decorator's parameters
        wait=wait_exponential(multiplier=1, min=4, max=60),
        retry=retry_if_exception_type((
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.HTTPError  # Filtered for non-retryable status codes in the method
        )),
        # before_sleep=before_sleep_log(logging.getLogger("tenacity"), logging.INFO), # Optional
        reraise=True  # This is a direct keyword argument of @retry
    )
    def _perform_request(self, url: str, headers: Dict[str, str]) -> requests.Response:
        """Internal method to perform the GET request, wrapped by tenacity."""
        current_time = time.time()
        elapsed_since_last = current_time - self.last_request_time
        if elapsed_since_last < self.request_interval_seconds:
            sleep_duration = self.request_interval_seconds - elapsed_since_last
            if not self.logger:
                print(f"Rate limiting: sleeping for {sleep_duration:.2f} seconds.")
            else:
                self.logger.log(f"Rate limiting: sleeping for {sleep_duration:.2f} seconds.")
            time.sleep(sleep_duration)

        response = requests.get(
            url,
            headers=headers,
            timeout=(15, 45)  # (connect_timeout, read_timeout) in seconds
        )
        self.last_request_time = time.time()

        if response.status_code == 429:
            retry_after_str = response.headers.get("Retry-After")
            if retry_after_str:
                try:
                    retry_after_seconds = int(retry_after_str)
                    # Respect Retry-After, ensure it's not excessively long for a single try
                    # Tenacity will handle longer waits between attempts if needed.
                    # Cap this immediate sleep to avoid one attempt taking too long.
                    sleep_for = min(retry_after_seconds, 60)
                    self.logger.log(
                        f"Received 429. Honoring Retry-After: sleeping for {sleep_for} seconds (original: {retry_after_seconds}s)."
                    )
                    time.sleep(sleep_for)
                    self.last_request_time = time.time() # Update after this enforced sleep
                except ValueError:
                    self.logger.log(f"Received 429 with invalid Retry-After header: {retry_after_str}")

        response.raise_for_status() # Raise HTTPError for 4xx/5xx responses
        return response

    def fetch_data(self) -> Optional[Dict[str, Any]]:
        """
        Sends a GET request to the specified endpoint with current parameters.
        Handles retries and rate limiting.
        Returns JSON data or None on failure.
        """
        try:
            url = self.generate_request_url()
        except ValueError as e:
            self.logger.log(f"Failed to generate request URL: {e}")
            return None

        headers = {'Accept': 'application/json'}

        try:
            response = self._perform_request(url, headers)
            return response.json()
        except requests.exceptions.HTTPError as e:
            # This catches HTTP errors if retries exhausted or non-retryable (e.g., 400, 401, 403, 404)
            status_code = e.response.status_code if e.response is not None else "Unknown"
            response_text = e.response.text if e.response is not None else "No response body"
            self.logger.log(
                f"HTTP error {status_code} fetching data from {url} after retries (if any). Response: {response_text}"
            )
            return None
        except requests.exceptions.RequestException as e:
            # This catches other network errors (Timeout, ConnectionError) if retries exhausted
            self.logger.log(f"Request failed for {url} after all retries: {e}")
            return None
        except ValueError as e: # JSONDecodeError inherits from ValueError
            self.logger.log(f"Failed to decode JSON response from {url}: {e}")
            return None
        except Exception as e:
            print(f"An unexpected error occurred while fetching data from {url}: {e}")
            self.logger.log(f"An unexpected error occurred while fetching data from {url}: {e}")
            return None

    def get_dataframe(self) -> Optional[pd.DataFrame]:
        """
        Fetches data from the API and returns it as a pandas DataFrame.
        Returns DataFrame or None on failure.
        """
        json_data = self.fetch_data()

        if json_data is None:
            # fetch_data already logged the specific error
            self.logger.log("fetch_data returned None, cannot create DataFrame.")
            return None # Propagate failure

        if not isinstance(json_data, list):
            self.logger.log(f"Expected a list for DataFrame conversion, got {type(json_data)}. Data: {str(json_data)[:200]}")
            return None

        if not json_data: # Empty list
            self.logger.log("Received empty list from API, resulting in an empty DataFrame.")
            return pd.DataFrame() # Return empty DataFrame for empty list

        try:
            df = pd.DataFrame(json_data)
            if 't' in df.columns: # Assuming 't' is the standard Glassnode timestamp column
                # Attempt to convert to datetime, handling potential errors
                try:
                    df['t'] = pd.to_datetime(df['t'], unit='s', errors='coerce')
                    if df['t'].isnull().any():
                        self.logger.log("Some timestamp values in 't' column could not be converted and are now NaT.")
                except Exception as e:
                    self.logger.log(f"Error converting 't' column to datetime: {e}. Column 't' left as is or partially converted.")

            return df
        except Exception as e:
            self.logger.log(f"Failed to create DataFrame from fetched data: {e}", exc_info=True)
            self.logger.debug(f"Data that caused DataFrame error: {str(json_data)[:500]}")
            return None

def get_n_days_ago(days = 0):
    n_days_ago = (datetime.datetime.now() - datetime.timedelta(days=days))
    timestamp = int(time.mktime(n_days_ago.timetuple()))
    #self.logger.log(f'get date {n_days_ago.strftime("%Y-%m-%d %H:%M:%S")}')
    return timestamp
