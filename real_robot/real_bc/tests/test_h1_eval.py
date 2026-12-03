import json

import pytest

from real_bc.h1_eval import annotate, check_sidecar, h1_summary, write_report
from real_bc.io_utils import file_sha256, read_json, write_json


def trial(arm='SG', condition='low', outcome='wrong_place', **extra):
    return {'trial_id':'trial_001','run_id':'r','arm':arm,'condition':condition,
            'placement':'p','pair_id':'0','seed':17,'dry_run':False,'status':'complete',
            'outcome':outcome, **extra}


def test_crossing_primary_survives_failed_placement_and_none_is_not_applicable():
    rows=[trial('S',h1_crossing=False,pickup_success=True),
          trial('SG',trial_id='trial_002',h1_crossing=True,pickup_success=True),
          trial('S','none','success',trial_id='trial_003',pickup_success=True),
          trial('SG','none','success',trial_id='trial_004',pickup_success=True)]
    result=h1_summary(rows)
    assert result['primary_conditions']==['low','high']
    assert result['tables']['low_high']['SG']['crossing']['rate']==1
    assert result['tables']['low']['SG']['complete_success']['rate']==0
    assert result['tables']['none']['SG']['crossing'] is None
    assert result['tables']['none']['SG']['pickup']['rate']==1
    assert result['SG_minus_S']['low']['crossing']==1
    assert result['paired_crossing'][0]['category']=='SG_only_crossed'
    assert len(result['paired_crossing'])==1


@pytest.mark.parametrize('posture',['on_side','inverted','upright'])
def test_placement_accepts_non_upright_and_records_posture_without_changing_original(tmp_path,posture):
    path=tmp_path/'trial.json';write_json(path,trial(outcome='success'))
    before=file_sha256(path)
    answers=iter(['y','y','y',posture,'operator observed posture'])
    output=tmp_path/'annotations/trial_001.json'
    note=annotate(path,output,prompt=lambda _:next(answers))
    assert file_sha256(path)==before
    assert note['placement_in_frame'] is True and note['placement_posture']==posture
    assert note['posture_notes']=='operator observed posture'
    check_sidecar(read_json(path),path,note)
    with pytest.raises(FileExistsError):annotate(path,output)
    changed=read_json(path);changed['notes']='later edit';write_json(path,changed)
    with pytest.raises(ValueError,match='changed after scoring'):check_sidecar(changed,path,note)


def test_none_skips_crossing_question_and_initialization_counts_as_attempt(tmp_path):
    path=tmp_path/'trial.json';write_json(path,trial(condition='none'))
    questions=[];answers=iter(['n','n','not_applicable','no pickup'])
    def prompt(q):questions.append(q);return next(answers)
    note=annotate(path,tmp_path/'note.json',prompt=prompt)
    assert note['obstacle_crossing_success'] is None
    assert not any('H1 crossing' in q for q in questions)
    failed=tmp_path/'failed.json';write_json(failed,trial(outcome='initialization_failed'))
    note=annotate(failed,tmp_path/'failed_note.json',prompt=lambda _:pytest.fail('no robot motion'))
    assert note['pickup_success'] is note['obstacle_crossing_success'] is False
    result=h1_summary([trial(outcome='initialization_failed',h1_crossing=False,pickup_success=False)])
    assert result['tables']['low']['SG']['crossing']['attempts']==1
    assert result['tables']['low']['SG']['crossing']['rate']==0


def test_unknown_not_treated_as_failure_or_removed_from_denominator():
    result=h1_summary([trial(h1_crossing=True,pickup_success=True),
                       trial(trial_id='trial_002',placement='p2')])
    m=result['tables']['low']['SG']['crossing']
    assert m['attempts']==2 and m['successes']==1 and m['unknown']==1
    assert m['rate'] is None and m['wilson95']==[None,None]


@pytest.mark.parametrize('exception',[EOFError,KeyboardInterrupt])
def test_interruption_retains_partial_answers_without_touching_original(tmp_path,exception):
    p=tmp_path/'trial.json';write_json(p,trial());before=file_sha256(p)
    count=[0]
    def prompt(q):
        count[0]+=1
        if count[0]==1:return 'y'
        raise exception()
    out=tmp_path/'annotation.json'
    annotate(p,out,prompt=prompt)
    assert not out.exists() and file_sha256(p)==before
    partial=read_json(str(out)+'.partial')
    assert partial['status']=='interrupted' and partial['pickup_success'] is True
    assert partial['obstacle_crossing_success'] is None


def test_report_has_separate_none_column_and_does_not_infer_new_primary_from_old_outcome(tmp_path):
    root=tmp_path/'formal';path=root/'trial_001/trial.json'
    path.parent.mkdir(parents=True)
    write_json(path,trial(outcome='success',obstacle_crossing_success=True))
    result=write_report(root,tmp_path/'annotations',tmp_path/'report')
    assert result['tables']['low']['SG']['crossing']['unknown']==1
    assert result['tables']['low']['SG']['complete_success']['rate']==1
    text=(tmp_path/'report/REPORT.md').read_text()
    assert 'none (baseline capability) | low | high' in text and 'not applicable' in text
    with pytest.raises(FileExistsError):write_report(root,tmp_path/'annotations',tmp_path/'report')


def test_contradictory_crossing_rejected_and_dry_runs_excluded(tmp_path):
    path=tmp_path/'trial.json';write_json(path,trial())
    answers=iter(['n','y','n','n','not_applicable','failed grasp'])
    note=annotate(path,tmp_path/'note.json',prompt=lambda _:next(answers))
    assert note['obstacle_crossing_success'] is False
    result=h1_summary([trial(h1_crossing=True,dry_run=True)])
    assert result['tables']['low']['SG']['crossing']['attempts']==0
