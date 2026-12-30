"""Conservative English phrase templates for user-reviewed known signs.
These are composition aids, not estimates of free-form ISL grammar or translation.
Unknown or ambiguous sequences are left unchanged for manual review.
"""
import re
ALIASES={'goodmorning':'good morning','thankyou':'thank you','youareperfect':'you are perfect','tommorow':'tomorrow','umberlla':'umbrella'}
PRONOUN={'i':('I','am'),'you':('You','are'),'he':('He','is'),'she':('She','is'),'we':('We','are'),'they':('They','are'),'it':('It','is')}
ADJ={'happy','sad','sick','healthy','angry','pleased','good','bad','strong','weak','hot','cold','warm','cool','young','old','tired','beautiful','nice'}
OCCUPATION={'student','teacher','doctor','lawyer','waiter','patient','manager','artist','actor','reporter','police','worker'}
SINGLE={'hello':'Hello!','thank you':'Thank you.','good morning':'Good morning.','good afternoon':'Good afternoon.','good evening':'Good evening.','good night':'Good night.','how are you':'How are you?','you are perfect':'You are perfect.','sorry':'Sorry.','help':'Help.','stop':'Stop.','welcome':'Welcome.','sit':'Sit.','stand':'Stand.'}
def normalize(word):
    word=' '.join(re.sub(r'^\s*\d+\.\s*','',str(word)).lower().split());return ALIASES.get(word,word)
def suggest(tokens):
    words=[normalize(t) for t in (tokens or []) if str(t).strip()]
    if not words:return '', 'Add reviewed signs first.'
    if len(words)==1 and words[0] in SINGLE:
        text=SINGLE[words[0]]
    elif len(words)==2 and words[0] in PRONOUN and words[1] in ADJ:
        name,verb=PRONOUN[words[0]];text=f'{name} {verb} {words[1]}.'
    elif len(words)==2 and words[0] in ('i','you','he','she') and words[1] in OCCUPATION and words[1]!='police':
        name,verb=PRONOUN[words[0]];article='an' if words[1][0] in 'aeiou' else 'a';text=f'{name} {verb} {article} {words[1]}.'
    else:return '', 'No reviewed English template matches. Keep the sign order or write a correction yourself.'
    return text,'English composition suggestion only. The signer must confirm the intended meaning before using it.'
def parse_reviewed_sequence(text,expected_count,vocabulary):
    lines=[line.strip() for line in (text or '').splitlines() if line.strip()]
    if not expected_count:return [],'Recognize a paused video first.'
    if len(lines)!=expected_count:return [],f'Review exactly {expected_count} signs, one per line.'
    allowed={normalize(v):v for v in vocabulary};tokens=[]
    for i,line in enumerate(lines,1):
        key=normalize(line)
        if key not in allowed:return [],f'Sign {i} is uncertain or not in the selected vocabulary. Correct it before adding.'
        tokens.append(allowed[key])
    return tokens,f'{len(tokens)} signs reviewed.'
