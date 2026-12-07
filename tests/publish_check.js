const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const start = html.indexOf('publishButton.onclick = async');
const end = html.indexOf('if (inColab)', start);
assert(start >= 0 && end > start);
const button = {};
const status = {textContent:''};
const fields = {'.rf-gee-project':{value:'test-project'}, '.rf-gee-folder':{value:''}};
const requests = [];
let replies = [];
const context = {publishButton:button, storageStatus:status, completedResultId:'result-1',
  jobRunning:false, publishRunning:false, panelNode:{querySelector:name=>fields[name]},
  updateModelAction() {}, setTimeout:fn=>fn(), console:{error() {}},
  jobRequest:async (kind,args)=>{requests.push([kind,args]); return replies.shift();}};
vm.runInNewContext(html.slice(start,end),context);
(async () => {
  await button.onclick();
  assert.equal(requests.length,0);
  assert(status.textContent.includes('Indique el proyecto'));
  fields['.rf-gee-folder'].value='projects/test-project/assets/fire';
  replies=[{state:'running'},{state:'submitted',gee_status:'RUNNING'},
           {state:'done',asset:'projects/test-project/assets/fire/result',drive_files:{path:'/drive/result.tif'}}];
  await button.onclick();
  assert.equal(requests[0][0],'publish');
  assert.equal(requests[0][1][0],'result-1');
  assert.equal(requests[0][1][1].gee_folder,fields['.rf-gee-folder'].value);
  assert(status.textContent.includes('/drive/result.tif'));
  assert(status.textContent.includes('projects/test-project/assets/fire/result'));
  assert.equal(context.publishRunning,false);
  replies=[{state:'error',error:'test failure'}];
  await button.onclick();
  assert(status.textContent.includes('test failure'));
  assert.equal(context.publishRunning,false);
  console.log('Publish UI validation, progress, completion and failure recovery verified.');
})().catch(error=>{console.error(error); process.exitCode=1;});
