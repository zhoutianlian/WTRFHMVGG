import time
import datetime
import pandas as pd
import requests
import sys

from liq_dataflow.utils.config_loader import load_config
from pathlib import Path

from typing import Optional, Dict, Any
from urllib.parse import urlencode

from liq_dataflow.scheduler.retry import retry


class GlassnodeClient:
    """
    A client to interact with the Glassnode API to fetch cryptocurrency data.
    refer to glassnode API docs
    https://docs.glassnode.com/basic-api/endpoints/

    Attributes:
      api_key (str): Your Glassnode API key.
      base_url (str): Base URL for the Glassnode API.
      params (dict): Dictionary to store request parameters.
    """
    def __init__(self, logger):
        self.current_dir = Path(__file__).parent
        self.config = load_config(self.current_dir / 'config.yaml')
        self.api_key = self.config['glassnode']["api_key"]
        self.base_url = self.config['glassnode']["base_url"]
        self.params: Dict[str, Any] = {}
        self.last_request_time: float = 0  # To handle rate limiting
        self._endpoint = ""
        self.logger = logger


    @property
    def endpoint(self) -> str:
        return self._endpoint

    @endpoint.setter
    def endpoint(self, value: str):
        if not isinstance(value, str):
            raise ValueError("endpoint must be a string.")
        self._endpoint = value

    def set_parameter(self, key: str, value: Any):
        """
        Sets or release a parameter for the API request.
        query parameters:
        api_key(string): key of the client, not null
        a(string): asset symbol: BTC, not null
        s(integer): since, unix timestamp
        u(integer): until, unix timestamp
        i(string): frequency interval: 1h, 24h
        f(string): format: JSON, CSV
        timestamp_format(string): timestamp format: unix or humanized (RFC 3339)
        """

        self.params[key] = value

    def reset_parameters(self):
        """
        Resets all request parameters to an empty dictionary.
        """
        self.params = {}

    def generate_request_url(self) -> str:
        """
        Constructs the full API request URL with query parameters.

        Args:
            endpoint (str): The specific API endpoint (e.g., "metrics/addresses/active_count").
            asset (str, optional): The asset symbol (e.g., "BTC"). Defaults to None.

        Returns:
            str: The full URL for the API request.
        """
        url = f"{self.base_url}{self._endpoint}"
        query_params = self.params.copy()
        query_params['api_key'] = self.api_key
        if query_params:
            url += f"?{urlencode(query_params)}"
        return url

    @retry(max_retries=5, delay=2)
    def fetch_data(self) -> Optional[Dict[str, Any]]:
        """
        Sends a GET request to the specified endpoint with the current parameters.
        Returns:
            Optional[Dict[str, Any]]: The JSON response from the API if successful; otherwise, None.
        """
        url = self.generate_request_url()
        headers = {
            'Accept': 'application/json'
        }

        # Handle rate limiting: Glassnode allows 10 requests per minute for free tier
        current_time = time.time()
        elapsed = current_time - self.last_request_time
        if elapsed < 6:  # Wait for 6 seconds between requests
            time.sleep(6 - elapsed)

        try:
            response = requests.get(url, headers=headers)
            self.last_request_time = time.time()

            if response.status_code == 200:
                return response.json()
            else:
                self.logger.log(f"Error: Received status code {response.status_code}")
                self.logger.log(f"Response: {response.text}")
                return None
        except requests.exceptions.RequestException as e:
            self.logger.log(f"Request failed: {e}")
            return None

    def get_dataframe(self) -> Optional[pd.DataFrame]:
        """
        Fetches data from the API and returns it as a pandas DataFrame.
        Returns:
            Optional[pd.DataFrame]: DataFrame containing the API data if successful; otherwise, None.
        """
        data = None
        try:
            data = self.fetch_data()
        except Exception as e:
            if not self.logger:
                print(f"Failed to send message: {e}")
            else:
                self.logger.log(f"Failed to send message: {e}")
        if data is not None:
            df = pd.DataFrame(data)
            # Convert 't' (timestamp) to datetime if present
            if 't' in df.columns:
                df['t'] = pd.to_datetime(df['t'], unit='s')
            return df
        else:
            sys.exit(0)
            #return None

def get_n_days_ago(days = 0):
    n_days_ago = (datetime.datetime.now() - datetime.timedelta(days=days))
    timestamp = int(time.mktime(n_days_ago.timetuple()))
    #self.logger.log(f'get date {n_days_ago.strftime("%Y-%m-%d %H:%M:%S")}')
    return timestamp
