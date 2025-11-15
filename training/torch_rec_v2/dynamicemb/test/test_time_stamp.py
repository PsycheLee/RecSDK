import pytest
import dynamicemb_extensions as de

def test_device_timestamp():
    assert de.device_timestamp() > 0
    print(de.device_timestamp())