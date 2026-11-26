import unittest

from app.api.health import get_health
from app.main import app


class HealthEndpointTests(unittest.TestCase):
    def test_health_route_registered(self) -> None:
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/health", paths)

    def test_get_health_payload(self) -> None:
        response = get_health()
        self.assertEqual(response.status, "ok")
        self.assertTrue(response.app_name)
        self.assertTrue(response.timestamp)


if __name__ == "__main__":
    unittest.main()
