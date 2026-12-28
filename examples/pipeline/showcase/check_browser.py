"""Optional Chromium checks of the offline page. Set CHROME_BIN to use an existing browser."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(page):
    page.set_default_timeout(6000)
    failures = []
    page.on("pageerror", lambda e: failures.append(str(e)))
    page.on("request", lambda r: failures.append(r.url) if not r.url.startswith("file:") else None)
    page.goto(Path(__file__).with_name("index.html").resolve().as_uri())
    assert page.locator("#cell-125").get_attribute("aria-pressed") == "true"
    assert "259" in page.locator("#result").inner_text()
    page.locator("#cell-125").press("ArrowRight")
    assert page.locator("#x").input_value() == "-2"
    page.locator("#next-0").click()
    assert page.locator("#x").input_value() == "1"
    page.locator("#sat-1").click()
    assert page.locator("#grid .hiddenTie").count() == 32
    page.evaluate("""() => {
      const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b)) throw Error(JSON.stringify([a,b]))};
      const nums=()=>Array.from(document.querySelectorAll('#result .out strong'),n=>Number(n.textContent.replace('−','-')));
      for(const z of [0,1]){
        state.sat=z; render();
        for(const [x,o,v,r] of db.profiles[z].rows){
          updateByte(x); eq(nums(),[o,v,r]);
          eq(document.querySelector('#result .path b').textContent,String(134+x+128));
        }
      }
      state.sat=0; state.mode=1; render();
      const even=x=>{
        const q=Math.floor(x/2);
        return x%2===0 || q%2===0 ? q : q+1;
      };
      let hits=[];
      for(let a=-128;a<128;a++)for(let b=-128;b<128;b++){
        const w=pairDecision(a,b);
        const want=Number(even(b)>even(a));
        eq(w,[want,Number(Math.floor((b+1)/2)>Math.floor((a+1)/2)),want]);
        if(w[0]!==w[1]){hits.push([a,b,...w]); updatePair(a,b); eq(nums(),w);}
      }
      eq(hits,db.changed);
      state.mode=2; render();
      for(let x=-128;x<=127;x++){
        updateFlags(x); eq(nums(),[127,127,127]);
        eq(document.querySelectorAll('#result .out .bad').length,Number(x===127));
      }
      state.mode=3;
      const groups=[0,1,2].map(g=>db.digits.cases.filter(row=>row[4]===g));
      eq(groups.map(g=>g.length),[12,24,4]);
      for(const [group,rows] of groups.entries()){
        for(const [pos,[id,label,a,b,_,codes]] of rows.entries()){
          Object.assign(state,{effect:group,sample:pos}); render();
          const q=codes.map(even), d=codes.map(x=>Math.floor((x+1)/2));
          eq([a,b],[q.indexOf(Math.max(...q)),d.indexOf(Math.max(...d))]);
          eq(group,label===a?0:label===b?1:2);
          eq(nums(),[a,b,a]);
          eq(document.querySelectorAll('.glyph i').length,64);
          eq(document.querySelectorAll('.digit-scores .won').length,3);
          eq(Array.from(document.querySelectorAll('.digit-scores tbody tr'),row=>
            Array.from(row.cells,c=>Number(c.textContent.replace('−','-')))),
            codes.map((x,c)=>[c,x,q[c],d[c],q[c]]));
          if(!$('command').textContent.includes('['+codes.join(',')+']')) throw Error('bad row '+id);
        }
      }
      state.sample=0; state.effect=0;
      state.tab=1;
      for(const bad of [0,1]){
        state.bad=bad; render();
        for(let n=0;n<4;n++)for(let d=0;d<4;d++){
          updateMatrix(n,d);eq(nums(),[1,Number(!bad||n===d),bad?n:d]);
        }
      }
      state.tab=2;
      db.model.shards.forEach(([size,head,count,layer,start],idx)=>{
        state.shard=idx;render();
        eq(document.querySelector('.range code').textContent,'bytes='+start+'-'+(start+7167));
        if(!$('command').textContent.includes('layers.'+layer+'.')) throw Error('wrong layer');
      });
      state.lookup=1; render();
      // Check contiguity across all token rows, including the boundary with the next tensor.
      let begin=9376;
      for(let i=0;i<152064;i++){
        const [lo,hi]=embeddingRange(i);
        eq([lo,hi],[begin,begin+7167]);
        begin=hi+1;
      }
      eq(begin,db.model.shards[0][4]);
      for(const i of [0,42,9999,65536,152063]){
        updateEmbedding(i);
        eq(document.querySelector('.range code').textContent,'bytes='+embeddingRange(i).join('-'));
        eq($('token').valueAsNumber,i);
        if(!$('command').textContent.endsWith('--rows '+i+' 1')) throw Error('wrong request');
      }
      state.lookup=0;
      state.tab=3;
      for(const mask of [0,1])for(const slot of [0,1,2])for(const hidden of [0,1]){
        Object.assign(state,{slot,mask,hidden});render();
        eq(document.querySelectorAll('.out .bad').length,Number(mask&&slot===1));
      }
    }""")
    for width in [320, 360, 390, 511, 650, 730, 890, 891, 1024, 1280, 1600]:
        page.set_viewport_size({"width": width, "height": 920})
        for lang in ["zh", "en"]:
            errors = page.evaluate("""lang=>{
              let failed=[];
              for(const [tab,mode,sat,lookup=0] of [[0,0,0],[0,0,1],[0,1,0],[0,2,0],[0,3,0],[1,0,0],[2,0,0],[2,0,0,1],[3,0,0]]){
                Object.assign(state,{lang,tab,mode,sat,lookup});render();
                const nodes=[...document.querySelectorAll('body,nav,section,button,.hero,.bar,.cmd,.range,.path,.out,.line,.out>div,.seg,.digit-scores td,.digit-scores th,.digit-totals')];
                for(const el of nodes) if(el.scrollWidth>el.clientWidth+1)
                  failed.push([tab,mode,el.id||el.className,el.clientWidth,el.scrollWidth]);
                for(const el of document.querySelectorAll('.slide>span')) if(el.offsetHeight>24)
                  failed.push([tab,mode,'wrapped slider endpoint']);
              }
              return failed;
            }""", lang)
            if errors:
                failures.append((width, lang, errors[:6]))
    page.evaluate("() => {state.hidden=0; render();}")
    page.click("#lang")
    page.click("#mask-1")
    page.click("#hidden-1")
    assert page.locator(".bits .hidden").all_text_contents() == ["00", "ff"]
    page.click("#tab-1")
    page.click("#pulse-4")
    assert page.locator(".out strong").all_text_contents() == ["1", "0", "1"]
    page.click("#bad-0")
    assert page.locator(".out strong").all_text_contents() == ["1", "1", "0"]
    page.click("#tab-2")
    page.click("#shard-0")
    assert page.locator(".range code").text_content() == "bytes=1090004128-1090011295"
    page.click("#lookup-1")
    page.click("#jump-0")
    assert page.locator(".range code").text_content() == "bytes=9376-16543"
    page.locator("#token-slide").press("End")
    assert page.locator(".range code").text_content() == "bytes=1089996960-1090004127"
    for invalid in ["152064", "-1", "1.5", ""]:
        page.fill("#token", invalid)
        assert page.locator("#rowhint").is_visible()
        assert page.locator(".range code").count() == 0
        assert page.locator("#copy-0").is_disabled()
    page.fill("#token", "42")
    assert page.locator(".range code").text_content() == "bytes=310432-317599"
    assert page.locator("#copy-0").is_enabled()
    page.click("#lookup-0")
    page.click("#tab-0")
    page.click("#mode-1")
    page.click("#pair-0")
    assert page.locator(".out strong").all_text_contents() == ["1", "0", "1"]
    page.click("#mode-3")
    assert page.locator(".out strong").all_text_contents() == ["4", "1", "4"]
    page.click("#effect-1")
    assert page.locator(".out strong").all_text_contents() == ["4", "7", "4"]
    page.click("#effect-2")
    page.click("#digit--1")
    assert "1364" in page.locator("#digit-view").inner_text()
    page.click("#digit-1")
    assert page.locator(".out strong").all_text_contents() == ["3", "9", "3"]
    if failures:
        raise AssertionError(failures[:16])
    print("Passed offline browser checks across 11 widths and two languages")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROME_BIN"))
        try:
            check(browser.new_page(offline=True))
        finally:
            browser.close()
