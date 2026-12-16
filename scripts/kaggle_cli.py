"""在 Python 3.8 下调用官方 Kaggle CLI，并兼容显式 HTTPS 代理。"""

import os
from urllib.request import getproxies, proxy_bypass

from kaggle import api
from kaggle.api_client import ApiClient
from kaggle.cli import main

if __name__ == "__main__":
    # 旧版 CLI 的匿名模式不会主动配置系统代理，保持 TLS 校验开启。
    config = api.api_client.configuration
    proxy = getproxies().get("https")
    if proxy and not proxy_bypass("www.kaggle.com"):
        config.proxy = proxy
    trust = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
    if trust:
        config.ssl_ca_cert = trust
    api.api_client = ApiClient(config)
    main()
