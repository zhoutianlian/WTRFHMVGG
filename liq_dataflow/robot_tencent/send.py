import logging
import requests
import base64
import hashlib
from pathlib import Path
import io

from liq_dataflow.core_config.settings import IS_TESTING
from liq_dataflow.utils.config_loader import load_config
from liq_dataflow.scheduler.retry import retry
import matplotlib.pyplot as plt


def img_base64(fig):
    """
    save img into buffer
    :param fig:
    :return:
    """
    # 申请缓冲地址
    buffer = io.BytesIO()  # using buffer,great way!
    # 把plt的内容保存在内存中
    fig.savefig(buffer, format='png')
    img=buffer.getvalue()
    # 或者直接读取二进制，转换base64
    base64_png = base64.b64encode(img)
    #fig.close()
    buffer.close()
    return base64_png, img


class RobotTencent():
    """
    Ask the Tencent Wechat robot to send info to client
    refer to document
    https://developer.work.weixin.qq.com/document/path/91770#%E5%9B%BE%E6%96%87%E7%B1%BB%E5%9E%8B
    """

    def __init__(self, logger, url_name='internal_url'):
        self.current_dir = Path(__file__).parent
        config_path = self.current_dir / "config.yaml"
        self.config = load_config(config_path)
        self.url = self.config['robot'][url_name]
        self.logger = logger

    def send_pic(self, fig):
        if IS_TESTING:
            return
        base64_png, img = img_base64(fig)
        base64_data = str(base64_png, encoding='utf-8')
        # pic md5 value
        md = hashlib.md5()
        md.update(img)
        res1 = md.hexdigest()

        # ask robot to send pic info
        headers = {"Content-Type": "application/json"}
        data = {
            "msgtype": "image",
            "image": {
                "base64": base64_data ,
                "md5": res1
            }
        }
        r = requests.post(self.url, headers=headers, json=data)
        plt.close()

    def send_text(self, text):
        if IS_TESTING:
            return
        headers = {"Content-Type": "application/json"}
        data = {
            "msgtype": "text",
            "text": {
                "content":text,
                "mentioned_list":
                ["@all"]
            }
        }
        r = requests.post(self.url, headers=headers, json=data)

    @retry(max_retries=3, delay=2)
    def send_to_client(self, content, is_image=False):
        """
        Send a message or image to the client using the Tencent robot.
        :param content: The text message or image URL to send.
        :param is_image: Whether the content is an image.
        """
        if IS_TESTING:
            return
        try:
            # Simulate sending logic (replace with actual Tencent robot API call)
            if is_image:
                self.logger.log(f"Sending image: {content}", level=logging.INFO)
                # Call Tencent robot API to send image
                self.send_pic(content)

            else:
                self.logger.log(f"Sending message: {content}", level=logging.INFO)
                # Call Tencent robot API to send text
                self.send_text(content)

            self.logger.log("Message sent successfully.", level=logging.INFO)
        except Exception as e:
            self.logger.log(f"Failed to send message: {e}", level=logging.ERROR)
            raise
