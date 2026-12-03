"""Run:  python -m unittest discover -s tests   (also works with pytest)"""
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app import create_app
from preprocess import clean_text


class CleaningTests(unittest.TestCase):
    def test_keeps_negation_strips_noise(self):
        out = clean_text("<b>I DON'T like it!!!</b> see http://x.com  sooooo bad 123")
        self.assertIn("not", out.split()); self.assertIn("like", out)
        for bad in ("http", "<", "123"):
            self.assertNotIn(bad, out)
        self.assertIn("soo", out.split())

    def test_non_string(self):
        self.assertEqual(clean_text(None), "")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = create_app().test_client()

    def test_predict(self):
        r = self.c.post("/predict", json={"text": "Excellent quality, highly recommend."}); d = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertIn(d["label"], {"Positive", "Neutral", "Negative"})
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1, places=1)

    def test_batch(self):
        d = self.c.post("/predict_batch", json={"texts": ["good", "bad"]}).get_json()
        self.assertEqual(len(d["predictions"]), 2)

    def test_validation(self):
        self.assertEqual(self.c.post("/predict", json={"text": "  "}).status_code, 400)
        self.assertEqual(self.c.post("/predict", data="nope").status_code, 400)
        self.assertEqual(self.c.post("/predict", json={"text": "x" * 6000}).status_code, 413)

    def test_pages(self):
        self.assertEqual(self.c.get("/health").status_code, 200)
        self.assertEqual(self.c.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
