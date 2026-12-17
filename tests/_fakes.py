"""Test doubles shared by more than one test module."""

import requests


class FakeResponse:
    """A ``requests`` response: a status code and a JSON body."""

    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return self._json
