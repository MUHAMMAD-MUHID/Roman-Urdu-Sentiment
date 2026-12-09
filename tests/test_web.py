import re
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "sentiment/web"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
SCRIPT = (WEB / "app.js").read_text(encoding="utf-8")
STYLE = (WEB / "style.css").read_text(encoding="utf-8")


class WebPageTests(unittest.TestCase):
    def test_every_id_the_script_reads_exists_in_the_page(self):
        used = set(re.findall(r'byId\("([\w-]+)"\)', SCRIPT))
        defined = set(re.findall(r'\bid="([\w-]+)"', HTML))
        self.assertEqual(sorted(used - defined), [])

    def test_in_page_links_point_at_real_views_and_sections(self):
        views = set(re.findall(r'<section class="view" id="view-(\w+)"', HTML))
        self.assertEqual(views, {"product", "try", "api", "performance", "realtime"})
        for target in re.findall(r'href="#(\w+)"', HTML):
            self.assertIn(target, views | {"main"})
        defined = set(re.findall(r'\bid="([\w-]+)"', HTML))
        for target in re.findall(r'data-jump="([\w-]+)"', HTML):
            self.assertIn(target, defined)
        for selector in re.findall(r'data-copy="#([\w-]+)"', HTML):
            self.assertIn(selector, defined)

    def test_tab_buttons_control_existing_panels(self):
        defined = set(re.findall(r'\bid="([\w-]+)"', HTML))
        for panel in re.findall(r'aria-controls="([\w-]+)"', HTML):
            self.assertIn(panel, defined)

    def test_every_font_file_the_stylesheet_names_is_shipped(self):
        for name in re.findall(r"/fonts/([\w.-]+\.woff2)", STYLE):
            self.assertTrue((WEB / "fonts" / name).is_file(), name)

    def test_page_has_no_project_or_course_wording(self):
        text = HTML.lower()
        for phrase in ("semester", "requirement", "module", "local project demo", "playground"):
            self.assertNotIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
