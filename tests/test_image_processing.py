import io
import unittest

from PIL import Image

from app_modules.image_processing import load_image_to_pil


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


if __name__ == "__main__":
    unittest.main()
