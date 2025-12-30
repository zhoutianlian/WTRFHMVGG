import logging

from liq_dataflow.core_config.settings import DATA_DIR
from liq_dataflow.detrend_model.pipline import TrendRiskFactorStrategy

#
# def task_mpi(logger):
#     try:
#         logger.info("Running Market Pessimism Index Strategy...")
#         # Your task logic here
#         marketPessimismIndexStrategy = MarketPessimismIndexStrategy()
#         marketPessimismIndexStrategy.run()
#
#     except Exception as e:
#         logger.error(f"Task Running Market Pessimism Index Strategy Failed: {e}")
#
#
# def task_file_manager_mpi(logger):
#     try:
#         logger.info("Running File Manager for Market Pessimism Index Strategy...")
#         # Your task logic here
#         marketPessimismIndexStrategy = MarketPessimismIndexStrategy()
#         file_manager = marketPessimismIndexStrategy.new_file_manager()
#         file_manager.delete_old_files()
#
#     except Exception as e:
#         logger.error(f"Task Running File Manager for Market Pessimism Index Strategy Failed: {e}")
#

def task_trf(logger):
    try:
        logger.log("Running Trend Risk Factor Strategy...")
        # Your task logic here
        data_dir = DATA_DIR
        trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=None)
        trf_strategy.run()

    except Exception as e:
        logger.log(f"Task Running Trend Risk Factor Strategy Failed: {e}", logging.ERROR)


def task_file_manager_trf(logger):
    try:
        logger.log("Running File Manager for Trend Risk Factor Strategy...")
        # Your task logic here
        data_dir = DATA_DIR
        trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=None)
        file_manager = trf_strategy.new_file_manager()
        file_manager.delete_old_files()

    except Exception as e:
        logger.log(f"Task Running File Manager for Trend Risk Factor Strategy Failed: {e}", logging.ERROR)



