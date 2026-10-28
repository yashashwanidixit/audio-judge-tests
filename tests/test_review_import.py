import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'web_review'))
from build_data import build


class ReviewImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        for directory in ['audio','docs','web_review']:(self.root/directory).mkdir()
        audio=self.root/'audio/clip_001.wav'
        with wave.open(str(audio),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b'\x00\x00'*2400)
        self.sha=hashlib.sha256(audio.read_bytes()).hexdigest()
        (self.root/'inputs.jsonl').write_text(json.dumps(dict(clip_id='clip_001',file='audio/clip_001.wav',sha256=self.sha,duration_s=.1,split='dev'))+'\n')
        (self.root/'docs/reference_annotations.jsonl').write_text(json.dumps(dict(clip_id='clip_001',corpus='test'))+'\n')
        (self.root/'web_review/sources.json').write_text('{"folder_labels_model":null}')

    def tearDown(self):self.temp.cleanup()

    def result(self,model,run='full',sha=None,decision='accept'):
        folder=self.root/'results'/model/'runs'/run;folder.mkdir(parents=True)
        (folder/'results.jsonl').write_text(json.dumps(dict(clip_id='clip_001',sha256=sha or self.sha,decision=decision))+'\n')

    def test_missing_is_not_rejected(self):
        data=build(self.root)
        self.assertTrue(all(r['status']=='unavailable' for r in data['clips'][0]['results'].values()))

    def test_hash_mismatch_is_excluded(self):
        self.result('sq_llm',sha='wrong')
        data=build(self.root)
        self.assertEqual(data['clips'][0]['results']['sq_llm']['status'],'unavailable')
        self.assertEqual(len(data['rejected_imports']),1)

    def test_smoke_outputs_are_not_full_results(self):
        self.result('sq_llm',run='smoke5')
        self.assertEqual(build(self.root)['clips'][0]['results']['sq_llm']['status'],'unavailable')

    def test_named_results_and_review_preserved(self):
        self.result('sq_llm');self.result('salmonn_sqa',decision='review')
        row=build(self.root)['clips'][0]['results']
        self.assertEqual(row['sq_llm']['status'],'accepted');self.assertEqual(row['salmonn_sqa']['status'],'review')

    def test_preferred_run_does_not_silently_fall_back(self):
        self.result('sq_llm',run='old')
        (self.root/'web_review/sources.json').write_text(json.dumps(dict(folder_labels_model=None,
            preferred_runs={'sq_llm':'results/sq_llm/runs/new/results.jsonl'})))
        data=build(self.root)
        self.assertEqual(data['clips'][0]['results']['sq_llm']['status'],'unavailable')
        self.assertTrue(any('not substituted' in note for note in data['notices']))
        self.result('sq_llm',run='new',decision='reject')
        self.assertEqual(build(self.root)['clips'][0]['results']['sq_llm']['status'],'rejected')

    def test_gemini_attribution_requires_configuration(self):
        import shutil
        (self.root/'accepted').mkdir();shutil.copy2(self.root/'audio/clip_001.wav',self.root/'accepted/clip_001.wav')
        data=build(self.root)
        self.assertEqual(data['clips'][0]['results']['gemini']['status'],'unavailable')
        self.assertEqual(data['clips'][0]['results']['imported_labels']['status'],'accepted')
        (self.root/'web_review/sources.json').write_text('{"folder_labels_model":"gemini"}')
        data=build(self.root)
        self.assertEqual(data['clips'][0]['results']['gemini']['status'],'accepted')
        self.assertNotIn('imported_labels',data['clips'][0]['results'])


if __name__=='__main__':unittest.main()
