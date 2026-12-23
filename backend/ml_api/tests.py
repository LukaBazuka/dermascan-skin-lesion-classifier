import io
import shutil
import tempfile

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image

MEDIA = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=MEDIA)
class AnalyzeApiTests(TestCase):
    """The images are random noise: these tests check the API, not model quality."""

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(MEDIA, ignore_errors=True)
        super().tearDownClass()

    def test_image_is_classified(self):
        pixels = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        upload = SimpleUploadedFile("noise.png", buffer.getvalue(), content_type="image/png")
        response = self.client.post("/api/analyze/", {"image": upload})
        self.assertEqual(response.status_code, 201, response.content)
        self.assertIn(response.json()["result"], ("benign", "malignant"))

    def test_missing_image_is_rejected(self):
        self.assertEqual(self.client.post("/api/analyze/").status_code, 400)
