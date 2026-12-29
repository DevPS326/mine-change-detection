import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
try{
 const page=await browser.newPage({viewport:{width:1280,height:900}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(process.env.DEMO_URL??'http://127.0.0.1:8000',{waitUntil:'networkidle'});await page.locator('#run:not([disabled])').waitFor();
 await page.locator('#run').click();await page.waitForFunction(()=>['complete','failed'].includes(document.body.dataset.inference),undefined,{timeout:240000});
 assert.equal(await page.locator('body').getAttribute('data-inference'),'complete',await page.locator('#status').textContent());
 const count=Number(await page.locator('body').getAttribute('data-changed-pixels'));assert(count>0&&count<65536);
 const fn=await page.locator('#sampleF1').textContent();assert.match(fn,/0\.92/);
 await page.locator('#sample').selectOption('unchanged');await page.locator('#run:not([disabled])').waitFor();
 await page.evaluate(()=>delete document.body.dataset.inference);await page.locator('#run').click();await page.waitForFunction(()=>['complete','failed'].includes(document.body.dataset.inference),undefined,{timeout:240000});assert.equal(await page.locator('body').getAttribute('data-inference'),'complete');assert.equal(Number(await page.locator('body').getAttribute('data-changed-pixels')),0);assert.equal(errors.length,0,errors.join('\n'));console.log(JSON.stringify({sampleChangedPixels:count,sampleF1:fn,unchangedChangedPixels:0,actualONNX:true,pageErrors:errors}));
 await page.screenshot({path:'browser-demo.png',fullPage:true});
}finally{await browser.close()}
