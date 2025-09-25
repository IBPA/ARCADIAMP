CHARACTER_DICT = [
    u'A', u'C', u'E', u'D', u'G', u'F', u'I', u'H', u'K', u'M', u'L',
    u'N', u'Q', u'P', u'S', u'R', u'T', u'W', u'V', u'Y'
]
#MAX_SEQUENCE_LENGTH = 50
MAX_SEQUENCE_LENGTH = 46
MAX_MIC = 4
max_mic_buffer = 0.1

character_to_index = {
    (character): i
    for i, character in enumerate(CHARACTER_DICT)
}


#Bigram
#for i, character1 in enumerate(CHARACTER_DICT):
#    for j, character2 in enumerate(CHARACTER_DICT):
#        character_to_index[(character1)+(character2)] = len(character_to_index)

#Trigram
#for i, character1 in enumerate(CHARACTER_DICT):
#    for j, character2 in enumerate(CHARACTER_DICT):
#        for k, character3 in enumerate(CHARACTER_DICT):
#            character_to_index[(character1)+(character2)+(character3)] = len(character_to_index)

#4-gram
#for i, character1 in enumerate(CHARACTER_DICT):
#    for j, character2 in enumerate(CHARACTER_DICT):
#        for k, character3 in enumerate(CHARACTER_DICT):
#            for k, character4 in enumerate(CHARACTER_DICT):
#                character_to_index[(character1)+(character2)+(character3)+(character4)] = len(character_to_index)


