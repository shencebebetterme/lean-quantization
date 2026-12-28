"""Optional Chromium checks for the offline paired experiment page."""

from hashlib import sha256
import os
import unittest

from playwright.sync_api import sync_playwright

import catalog
from report import PAGE, PROFILES, SPLITS, directory, load


def numbers(values):
    return [int(x.replace(",", "").split()[0]) for x in values]


class Browser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(executable_path=os.environ.get("CHROME_BIN"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(offline=True, locale="en-US")
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda event: self.errors.append(event.text)
                     if event.type == "error" else None)
        self.page.on("request", lambda req: self.errors.append(req.url)
                     if not req.url.startswith("file:") else None)
        self.page.goto(PAGE.as_uri())

    def tearDown(self):
        self.assertEqual(self.errors, [])
        self.assertTrue(self.page.is_hidden("#fault"))

    def test_all_runs_against_published_counts(self):
        results = self.page.evaluate("""() => {
          const id = v => document.getElementById(v);
          const choices = v => [...id(v).options].map(o=>o.value);
          function pick(k,v) { id(k).value=v; id(k).dispatchEvent(new Event('change')); }
          const table = [];
          for(const s of choices('split')){
            pick('split',s);
            for(const p of choices('profile')){
              pick('profile',p);
              for(const v of choices('variant')){
                pick('variant',v);
                for(const k of choices('k')){
                  pick('k',k);
                  const counts=['headline','bothHit','lost','gained','bothMiss','coverage',
                    'stemBytes','logitBytes','scoreBytes'].map(name=>id(name).textContent);
                  table.push([s,p,v,k,counts,id('jump').disabled]);
                }
              }
            }
          }
          return table;
        }""")
        self.assertEqual(len(results), 3 * 3 * 4 * 2)
        self.assertEqual(len({tuple(item[:4]) for item in results}), len(results))
        for split, name, mode, k, values, disabled in results:
            doc = load(directory(PROFILES[name]) / f"{split}.json")
            stats = doc["scores"]["modes"][mode]
            counts = stats["top" + k]
            layers = doc["body"]["modes"][mode]["changed_per_layer"]
            expected = [counts[key] for key in ("changed_set", "both_correct", "lost", "gained",
                                                "both_wrong", "classes_changed_set")]
            self.assertEqual(numbers(values), [*expected, layers[0], layers[-1],
                                               stats["errors"]["changed"]])
            self.assertEqual(disabled, counts["changed_set"] == 0)

    def test_single_lane_cases(self):
        page = self.page
        for name in SPLITS:
            page.select_option("#split", name)
            folder = directory(PROFILES["stem"])
            cases = load(folder / f"{name}.json")["cases"]
            first = cases["first_case_per_transition"]["strict_lost"]
            self.assertIn(f"#{first['row']} ", page.locator("#trial option:checked").text_content())
            self.assertIn(f"{first['original_i8']} → {first['candidate_i8']}", page.text_content("#lane"))
            self.assertIn(f"{first['accumulator']:,}", page.text_content("#arithmetic"))
            values = numbers(page.locator("#winners td").all_text_contents())
            self.assertEqual(values, [number for pair in zip(first["original_pair"],
                                                            first["candidate_pair"]) for number in pair])
            self.assertEqual(page.locator("#trial option").count(),
                             cases["top1_flips_by_changed_stem_bytes"]["1"])
            check = page.evaluate("""() => {
              const id = v => document.getElementById(v);
              const data=JSON.parse(id('observations').textContent).splits[id('split').value];
              const problems=[];
              data.stem.events.forEach((item,i)=>{
                id('trial').value=String(i);
                id('trial').dispatchEvent(new Event('change'));
                const cells=[...id('winners').querySelectorAll('td')].map(e=>Number(e.textContent));
                const ordered=[cells[0],cells[2],cells[1],cells[3]];
                if(!id('lane').textContent.includes(item.values.join(' → ')) ||
                   String(ordered)!==String(item.pairs.flat()) ||
                   id('prev').disabled!==(i===0) || id('next').disabled!==(i===data.stem.events.length-1))
                  problems.push(i);
              });
              return problems;
            }""")
            self.assertEqual(check, [])
            page.click("#prev")
            self.assertFalse(page.is_disabled("#next"))

    def test_navigation_and_languages(self):
        page = self.page
        self.assertEqual(page.text_content("#headline"), "293 winners changed")
        page.goto(PAGE.as_uri() + "?profile=stem&mode=single&split=matched&row=2676&lang=zh")
        self.assertIn("96", page.text_content("#headline"))
        self.assertIn("114,082", page.text_content("#arithmetic"))
        page.click("#language")
        self.assertIn("6 → 5", page.text_content("#lane"))
        self.assertEqual(page.locator("html").get_attribute("lang"), "en")
        page.select_option("#category", "677")
        self.assertEqual(page.locator("#examples li:nth-child(3)").get_attribute("class"), "lost")
        page.click("#jump")
        self.assertNotEqual(page.input_value("#category"), "677")
        self.assertGreater(page.locator("#examples li:not(.steady)").count(), 0)
        page.press("#layer", "End")
        self.assertIn("#64", page.text_content("#layerInfo"))
        self.assertIn("2,167,142", page.text_content("#layerInfo"))
        page.press("#layer", "Home")
        self.assertIn("5,382 / 4,014,080,000", page.text_content("#layerInfo"))
        for w in (320, 390, 760, 1152):
            page.set_viewport_size({"width": w, "height": 860})
            for scheme in ("light", "dark"):
                page.emulate_media(color_scheme=scheme)
                page.click("#language")
                self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), w)
                self.assertIn("114,082", page.text_content("#arithmetic"))

    def test_entire_synthetic_probe(self):
        page = self.page
        evidence = load(catalog.REPORT)
        self.assertEqual(page.input_value("#exception"), "5")
        self.assertEqual(page.locator("#seen0").text_content(), "0")
        for i, case in enumerate(evidence["cases"]):
            page.select_option("#exception", str(i))
            values = page.locator("#probeCodes tbody tr").all_text_contents()
            self.assertEqual(len(values), 3)
            codes = page.locator("#probeCodes tr:nth-child(2) td").all_text_contents()
            self.assertEqual(list(map(int, codes)), [case["mixed"], case["single"], case["mixed"]])
            for j, name in enumerate(SPLITS):
                count = page.text_content(f"#seen{j}").replace(",", "")
                self.assertEqual(int(count), evidence["observed"][name]["by_key"][i])
        with page.expect_download() as info:
            page.click("#download")
        raw = info.value.path().read_bytes()
        self.assertEqual(len(raw), 224*224*3)
        self.assertEqual(sha256(raw).hexdigest(), evidence["input_i8_sha256"])
        page.click("#language")
        self.assertEqual(page.input_value("#exception"), "11")
        self.assertIn("239,669", page.text_content("#slotTest"))

    def test_without_javascript(self):
        page = self.browser.new_page(offline=True, java_script_enabled=False)
        self.addCleanup(page.close)
        page.goto(PAGE.as_uri())
        self.assertIn("78 losses", page.inner_text("main"))
        self.assertIn("78 张由对变错", page.inner_text("main"))
        self.assertTrue(page.is_hidden("#experiment"))


if __name__ == "__main__":
    unittest.main()
