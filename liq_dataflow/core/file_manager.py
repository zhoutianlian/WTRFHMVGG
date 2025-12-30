import time
from pathlib import Path
import logging

from liq_dataflow.core.logger import Logger

class FileManager:
    def __init__(self, directories):
        """
        Initialize the file manager with a list of directories to manage.
        :param directories: List of directory paths.
        """
        self.directories = directories
        self.logger = Logger(Path(__file__).parent)

    def delete_old_files(self, age_in_hours=24):
        """
        Delete files older than a specified age in all managed directories.
        :param age_in_hours: Age threshold in hours (default: 24).
        """
        # Convert age to seconds
        age_in_seconds = age_in_hours * 3600

        # Get the current time
        current_time = time.time()

        # Iterate over all directories
        for directory in self.directories:
            # Iterate over files in the directory
            for file_path in Path(directory).glob("*"):
                if file_path.is_file():
                    try:
                        # Get the file's last modification time
                        file_mtime = file_path.stat().st_mtime

                        # Check if the file is older than the specified age
                        if current_time - file_mtime > age_in_seconds:
                            logging.log(f"Deleting {file_path} (last modified: {time.ctime(file_mtime)})")
                            file_path.unlink()  # Delete the file
                    except Exception as e:
                        logging.error(f"Error deleting {file_path}: {e}")
