"""Optional offline Chromium regression tests. See README.md for the Playwright setup."""

import json
import os
import unittest

from playwright.sync_api import sync_playwright

from refresh import HERE, read_rows


class Explorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(executable_path=os.environ.get("CHROME_BIN"))
        cls.addClassCleanup(cls.browser.close)
        cls.report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        cls.rows = read_rows((HERE / "Sensitivity.lean").read_text(encoding="utf-8"), "rows", 7)

    def setUp(self):
        self.page = self.browser.new_page(offline=True, locale="en-US")
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda entry: self.errors.append(entry.text)
                     if entry.type == "error" else None)
        self.page.on("request", lambda req: self.errors.append(req.url)
                     if not req.url.startswith("file:") else None)
        self.addCleanup(self.page.close)
        self.page.goto((HERE / "index.html").as_uri())
        self.assertIn("401,408", self.page.text_content("#verified"))

    def tearDown(self):
        self.assertEqual(self.errors, [])
        self.assertTrue(self.page.is_hidden("#error"))

    def test_each_position(self):
        self.assertIn("216.49966214", self.page.text_content("#singleMath"))
        self.assertIn("216.5", self.page.text_content("#doubleMath"))
        self.assertIn("194,118", self.page.text_content("#dot"))
        self.assertEqual(self.page.locator("#patch tr").count(), 9)
        displayed = self.page.evaluate("""() => {
            const trial = document.querySelector('#trial');
            const text = id => document.querySelector('#'+id).textContent;
            return Array.from({length:+trial.max},(_,i)=>{
              trial.value=i+1;
              trial.dispatchEvent(new Event('input'));
              const scores=Array.from(document.querySelectorAll('.meter-score'),e=>+e.textContent);
              return [text('location'),text('decision').split('  ·  ')[0],scores,
                      text('dot').split(' = ')[1],text('rest').split(' is ')[1].split('.')[0]];
            });
        }""")
        self.assertEqual(len(displayed), 542)
        for row, output in zip(self.rows, displayed, strict=True):
            index, acc, before, after, a, b, other = row
            pixel, c = divmod(index, 32)
            y, x = divmod(pixel, 112)
            self.assertEqual(output, [f"Row {y} · Col {x} · Channel {c}", f"{before} → {after}",
                                      [59, a, 55, b], f"{acc:,}", str(other)])

    def test_controls(self):
        page = self.page
        for name, count in [("flip", 232), ("tie", 105), ("keep", 205), ("all", 542)]:
            page.click(f'[data-filter="{name}"]')
            self.assertEqual(page.text_content("#number"), f"1 / {count}")
            self.assertTrue(page.is_disabled("#previous"))
            page.click("#next")
            self.assertEqual(page.text_content("#number"), f"2 / {count}")
            page.press("#trial", "End")
            self.assertTrue(page.is_disabled("#next"))
            page.press("#trial", "ArrowLeft")
            self.assertEqual(page.text_content("#number"), f"{count - 1} / {count}")
            page.press("#trial", "Home")
        page.check("#points")
        self.assertTrue(page.is_visible("#legend"))
        # Two channels share this patch. Repeated clicks traverse both.
        rect = page.locator("#image").bounding_box()
        y, x = divmod(57793 // 32, 112)
        for index in (57793, 57814, 57793):
            page.locator("#image").click(position={"x": (x + .75) * rect["width"] / 112,
                                                 "y": (y + .75) * rect["height"] / 112})
            self.assertIn(str(index), page.get_attribute("#trial", "aria-valuetext"))
        page.click("#language")
        self.assertEqual(page.get_attribute("html", "lang"), "zh-CN")
        self.assertIn("通道", page.text_content("#location"))
        self.assertIn("57793", page.get_attribute("#trial", "aria-valuetext"))
        page.click("#language")
        self.assertEqual(page.get_attribute("html", "lang"), "en")

    def test_traces(self):
        page = self.page
        for case, choices in self.report["cases"].items():
            page.select_option("#case", case)
            for mode in ("probe", "first", "single", "double", "portable"):
                page.select_option("#mode", mode)
                record = choices[mode]
                summary = page.text_content("#traceSummary")
                self.assertIn(f"{record['changed_activations']:,} of 6,896,777", summary)
                self.assertIn(f"{record['changed_scores']} of 1,001", summary)
                for label in ("score_653", "score_668"):
                    self.assertIn(f"{choices['source'][label]} → {record[label]}", summary)
                changes = record.get("changed_per_layer", [0] * 64)
                counts = page.locator("#table tr").evaluate_all(
                    "rows=>rows.map(row=>Number(row.cells[3].textContent.replaceAll(',','')))")
                self.assertEqual(counts, changes)
                page.press("#layer", "Home")
                self.assertIn(f"{changes[0]} / 401,408", page.text_content("#currentCount"))
                page.press("#layer", "End")
                self.assertIn(f"{changes[-1]} / 1,001", page.text_content("#currentCount"))
                self.assertEqual(page.locator("#table .active th").text_content(), "64")

    def test_reflow(self):
        page = self.page
        page.evaluate("document.querySelectorAll('details').forEach(el=>el.open=true)")
        page.check("#points")
        for theme in ("light", "dark"):
            page.emulate_media(color_scheme=theme)
            for _ in range(2):
                for width in (320, 375, 701, 736, 820, 1024, 1600):
                    page.set_viewport_size({"width": width, "height": 850})
                    self.assertTrue(page.evaluate(
                        "document.documentElement.scrollWidth<=window.innerWidth"),
                        (theme, width, page.get_attribute("html", "lang")))
                page.click("#language")

    def test_text_fallback(self):
        page = self.browser.new_page(offline=True, java_script_enabled=False)
        self.addCleanup(page.close)
        page.goto((HERE / "index.html").as_uri())
        self.assertTrue(page.is_hidden("#experiment"))
        summary = page.locator("main").inner_text()
        self.assertIn("Class 653 fell from 59 to 58", summary)
        self.assertIn("232 次", summary)


if __name__ == "__main__":
    unittest.main()
