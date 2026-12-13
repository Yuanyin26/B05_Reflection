"""One cancellable HTTP exchange. Input arrives through stdin, never argv."""

import json
import socket
import sys
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parameters = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    request = Request(parameters["url"], data=parameters["body"].encode("utf-8"),
                      headers=parameters["headers"], method="POST")
    try:
        with build_opener(NoRedirect()).open(request, timeout=parameters["timeout"]) as response:
            data = response.read(4 * 1024 * 1024 + 1)
    except HTTPError as exc:
        code = exc.code
        exc.close()
        sys.stderr.write(str(code))
        return 2
    except (URLError, TimeoutError, socket.timeout, OSError):
        return 3
    if len(data) > 4 * 1024 * 1024:
        return 4
    sys.stdout.buffer.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
