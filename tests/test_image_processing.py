import io
import unittest
from unittest.mock import patch

from PIL import Image

from app_modules.image_processing import (
    clear_u2net_session,
    get_u2net_session,
    load_image_to_pil,
)


class LoadImageToPilTests(unittest.TestCase):
    def test_downscales_large_images_without_changing_aspect_ratio(self):
        source = Image.new("RGB", (4160, 3120), "red")
        encoded = io.BytesIO()
        source.save(encoded, format="JPEG")

        result = load_image_to_pil(encoded)

        self.assertEqual(result.size, (1200, 900))
        self.assertEqual(result.mode, "RGB")

    def test_keeps_small_images_at_original_size(self):
        source = Image.new("RGB", (320, 240), "green")

        result = load_image_to_pil(source)

        self.assertEqual(result.size, (320, 240))
        self.assertEqual(source.size, (320, 240))

    def test_clearing_session_releases_cached_resource(self):
        clear_u2net_session()
        first_session = object()
        second_session = object()

        with patch(
            "app_modules.image_processing._init_session",
            side_effect=[first_session, second_session],
        ) as initialize:
            self.assertIs(get_u2net_session(), first_session)
            clear_u2net_session()
            self.assertIs(get_u2net_session(), second_session)

        self.assertEqual(initialize.call_count, 2)
        clear_u2net_session()


if __name__ == "__main__":
    unittest.main()
