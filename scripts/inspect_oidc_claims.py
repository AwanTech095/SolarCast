"""Show only the non-secret identity claims used by the AWS trust policy."""

import base64
import json
import os
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main() -> None:
    """Fetch an Actions OIDC token without printing or persisting the token."""
    url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + "&" + urlencode(
        {"audience": "sts.amazonaws.com"}
    )
    request = Request(url, headers={
        "Authorization": f"Bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"
    })
    with urlopen(request, timeout=15) as response:
        token = json.load(response)["value"]
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    print(f"OIDC subject: {claims['sub']}; audience: {claims['aud']}")


if __name__ == "__main__":
    main()
