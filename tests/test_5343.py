import collections

import os
import pymupdf
import pymupdf4llm


def test_5343():
    print()
    root = os.path.normpath(f'{__file__}/../../')
    
    if pymupdf.pymupdf_version_tuple <= (1, 28, 0):
        expected_markdown_chars = {
                'tests/test_5343_full.pdf': 2844,
                'tests/test_5343_nofooter.pdf': 969,
                'tests/test_5343_nopanels.pdf': 2680,
                'tests/test_5343_noshot.pdf': 2829,
                'tests/test_5343_notab.pdf': 2907,
                'tests/test_5343_visible.pdf': 981,
                }
    else:
        # Expect regression in >1.28.0.
        expected_markdown_chars = {
                'tests/test_5343_full.pdf': 163,
                'tests/test_5343_nofooter.pdf': 865,
                'tests/test_5343_nopanels.pdf': 2538,
                'tests/test_5343_noshot.pdf': 163,
                'tests/test_5343_notab.pdf': 1140,
                'tests/test_5343_visible.pdf': 874,
                }
            
    for name in (
            'tests/test_5343_full.pdf',
            'tests/test_5343_nofooter.pdf',
            'tests/test_5343_nopanels.pdf',
            'tests/test_5343_noshot.pdf',
            'tests/test_5343_notab.pdf',
            'tests/test_5343_visible.pdf',
            ):
        path = f'{root}/{name}'
        with pymupdf.open(path) as document:
            page = document[0]
            alpha = collections.Counter()
            for b in page.get_text('dict')['blocks']:
                for l in b.get('lines', []):
                    for s in l['spans']:
                        alpha[s.get('alpha')] += len(s['text'].strip())
            page.get_layout(return_raw=True)
            boxes = [f'{b["class_name"]}' for b in page.layout_information if isinstance(b, dict)]
            
            md = pymupdf4llm.to_markdown(pymupdf.open(path), use_ocr=False, write_images=False)
            probe = ['Planning Key', 'NETCH', 'Lead time scheduling', 'Enter the site', 'Order Planning']
            print(f'{name}: pymupdf {pymupdf.VersionBind}: text chars by alpha={dict(alpha)} | layout boxes={collections.Counter(boxes)} markdown chars={len(md)}  found: ' + ', '.join(f'{p}={"Y" if p in md else "n"}' for p in probe))
            assert len(md) == expected_markdown_chars[name]
