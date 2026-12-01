# Collection of example LTSs / IOTSs used for testing and benchmarking non-deterministic L#.
from aalpy.automata.Lts import Lts


def coffee_machine():
    """After a coin, the machine non-deterministically serves coffee (back to s0) or tea (to quiescent s2)."""
    return Lts.from_state_setup({
        's0': {('?', 'coin'): ['s1']},
        's1': {('?', 'coin'): ['s1'], ('!', 'coffee'): ['s0'], ('!', 'tea'): ['s2']},
        's2': {('?', 'coin'): ['s1']},
    })

def non_deterministic_example():
    return Lts.from_state_setup({
        's0': {('?', 'a'): ['s1', 's3']},
        's1': {('?', 'a'): ['s1'], ('!', 'x'):['s2']},
        's2': {('?', 'a'): ['s2']},
        's3': {('?', 'a'): ['s3']},
    })

def unstable_sul():
    return Lts.from_state_setup({
        's0': {('?', 'a'): ['s3', 's0'], ('?', 'b'): ['s0', 's2'], ('!', 'x'): ['s0']},
        's1': {('?', 'a'): ['s2'], ('?', 'b'): ['s0'], ('τ', None): ['s2']},
        's2': {('?', 'a'): ['s3'], ('?', 'b'): ['s1']},
        's3': {('?', 'a'): ['s2'], ('?', 'b'): ['s3', 's2']},
    })

def another_stable_example():
    return Lts.from_state_setup({
        's0': {('!', 'x'): ['s0'], ('?', 'a'): ['s1', 's2'], ('?', 'b'): ['s3', 's4']},
        's1': {('?', 'a'): ['s1'], ('?', 'b'): ['s4']},
        's2': {('!', 'y'): ['s2'], ('?', 'a'): ['s2'], ('?', 'b'): ['s2']},
        's3': {('?', 'a'): ['s3'], ('?', 'b'): ['s3']},
        's4': {('?', 'a'): ['s4', 's5'], ('τ', None): ['s3']},
        's5': {('?', 'a'): ['s5'], ('?', 'b'): ['s5'], ('!', 'x'): ['s5']},
    })

def mqtt_broker():
    return Lts.from_state_setup({
        's0': {('?', 'connect'): ['s0_connect'],
                ('?', 'disconnect'): ['s0_disconnect'],
                ('?', 'subscribe'): ['s0_subscribe'],
                ('?', 'unsubscribe'): ['s0_unsubscribe'],
                ('?', 'publish'): ['s0_publish'],
        },
        's1': {('?', 'connect'): ['s1_connect'],
                ('?', 'disconnect'): ['s1_disconnect'],
                ('?', 'subscribe'): ['s1_subscribe'],
                ('?', 'unsubscribe'): ['s1_unsubscribe'],
                ('?', 'publish'): ['s1_publish'],
        },
        's2': {('?', 'connect'): ['s2_connect'],
                ('?', 'disconnect'): ['s2_disconnect'],
                ('?', 'subscribe'): ['s2_subscribe'],
                ('?', 'unsubscribe'): ['s2_unsubscribe'],
                ('?', 'publish'): ['s2_publish'],
        },
        's0_connect': {
            ('?', 'connect'): ['s0_connect'],
            ('?', 'disconnect'): ['s0_connect'],
            ('?', 'subscribe'): ['s0_connect'],
            ('?', 'unsubscribe'): ['s0_connect'],
            ('?', 'publish'): ['s0_connect'],
            ('!', 'CONNACK'): ['s1']
        },
        's0_disconnect': {('?', 'connect'): ['s0_disconnect'],
                        ('?', 'disconnect'): ['s0_disconnect'],
                        ('?', 'subscribe'): ['s0_disconnect'],
                        ('?', 'unsubscribe'): ['s0_disconnect'],
                        ('?', 'publish'): ['s0_disconnect'],
                        ('!', 'CONCLOSED_ALL'): ['s0']},
        's0_subscribe': {('?', 'connect'): ['s0_subscribe'],
                        ('?', 'disconnect'): ['s0_subscribe'],
                        ('?', 'subscribe'): ['s0_subscribe'],
                        ('?', 'unsubscribe'): ['s0_subscribe'],
                        ('?', 'publish'): ['s0_subscribe'],
                        ('!', 'CONCLOSED_ALL'): ['s0']},
        's0_unsubscribe': {('?', 'connect'): ['s0_unsubscribe'],
                            ('?', 'disconnect'): ['s0_unsubscribe'],
                            ('?', 'subscribe'): ['s0_unsubscribe'],
                            ('?', 'unsubscribe'): ['s0_unsubscribe'],
                            ('?', 'publish'): ['s0_unsubscribe'],
                            ('!', 'CONCLOSED_ALL'): ['s0']},
        's0_publish': {('?', 'connect'): ['s0_publish'],
                        ('?', 'disconnect'): ['s0_publish'],
                        ('?', 'subscribe'): ['s0_publish'],
                        ('?', 'unsubscribe'): ['s0_publish'],
                        ('?', 'publish'): ['s0_publish'],
                        ('!', 'CONCLOSED_ALL'): ['s0']},
        's1_connect': {('?', 'connect'): ['s1_connect'],
                        ('?', 'disconnect'): ['s1_connect'],
                        ('?', 'subscribe'): ['s1_connect'],
                        ('?', 'unsubscribe'): ['s1_connect'],
                        ('?', 'publish'): ['s1_connect'],
                        ('!', 'CONCLOSED_ALL'): ['s0'],
                        ('!', 'CONNACK'): ['s1'],
                        ('!', 'CONCLOSED_UNSUB_ALL'): ['s1']},
        's1_disconnect': {('?', 'connect'): ['s1_disconnect'],
                        ('?', 'disconnect'): ['s1_disconnect'],
                        ('?', 'subscribe'): ['s1_disconnect'],
                        ('?', 'unsubscribe'): ['s1_disconnect'],
                        ('?', 'publish'): ['s1_disconnect'],
                        ('!', 'CONCLOSED_ALL'): ['s0'],
                        ('!', 'CONCLOSED'): ['s1'],
                        ('!', 'CONCLOSED_UNSUB_ALL'): ['s1']},
        's1_subscribe': {('?', 'connect'): ['s1_subscribe'],
                        ('?', 'disconnect'): ['s1_subscribe'],
                        ('?', 'subscribe'): ['s1_subscribe'],
                        ('?', 'unsubscribe'): ['s1_subscribe'],
                        ('?', 'publish'): ['s1_subscribe'],
                        ('!', 'SUBACK'): ['s2'],
                        ('!', 'CONCLOSED'): ['s1']},
        's1_unsubscribe': {('?', 'connect'): ['s1_unsubscribe'],
                            ('?', 'disconnect'): ['s1_unsubscribe'],
                            ('?', 'subscribe'): ['s1_unsubscribe'],
                            ('?', 'unsubscribe'): ['s1_unsubscribe'],
                            ('?', 'publish'): ['s1_unsubscribe'],
                            ('!', 'UNSUBACK_ALL'): ['s1'],
                            ('!', 'CONCLOSED'): ['s1']},
        's1_publish': {('?', 'connect'): ['s1_publish'],
                        ('?', 'disconnect'): ['s1_publish'],
                        ('?', 'subscribe'): ['s1_publish'],
                        ('?', 'unsubscribe'): ['s1_publish'],
                        ('?', 'publish'): ['s1_publish'],
                        ('!', 'PUBACK'): ['s1'],
                        ('!', 'CONCLOSED'): ['s1']},
        's2_connect': {('?', 'connect'): ['s2_connect'],
                        ('?', 'disconnect'): ['s2_connect'],
                        ('?', 'subscribe'): ['s2_connect'],
                        ('?', 'unsubscribe'): ['s2_connect'],
                        ('?', 'publish'): ['s2_connect'],
                        ('!', 'CONCLOSED_ALL'): ['s0'],
                        ('!', 'CONNACK'): ['s2'],
                        ('!', 'CONCLOSED'): ['s2'],
                        ('!', 'CONCLOSED_UNSUB_ALL'): ['s1']},
        's2_disconnect': {('?', 'connect'): ['s2_disconnect'],
                        ('?', 'disconnect'): ['s2_disconnect'],
                        ('?', 'subscribe'): ['s2_disconnect'],
                        ('?', 'unsubscribe'): ['s2_disconnect'],
                        ('?', 'publish'): ['s2_disconnect'],
                        ('!', 'CONCLOSED_ALL'): ['s0'],
                        ('!', 'CONCLOSED'): ['s2'],
                        ('!', 'CONCLOSED_UNSUB_ALL'): ['s1']},
        's2_subscribe': {('?', 'connect'): ['s2_subscribe'],
                        ('?', 'disconnect'): ['s2_subscribe'],
                        ('?', 'subscribe'): ['s2_subscribe'],
                        ('?', 'unsubscribe'): ['s2_subscribe'],
                        ('?', 'publish'): ['s2_subscribe'],
                        ('!', 'SUBACK'): ['s2'],
                        ('!', 'CONCLOSED'): ['s2']},
        's2_unsubscribe': {('?', 'connect'): ['s2_unsubscribe'],
                            ('?', 'disconnect'): ['s2_unsubscribe'],
                            ('?', 'subscribe'): ['s2_unsubscribe'],
                            ('?', 'unsubscribe'): ['s2_unsubscribe'],
                            ('?', 'publish'): ['s2_unsubscribe'],
                            ('!', 'UNSUBACK_ALL'): ['s1'],
                            ('!', 'CONCLOSED'): ['s2'],
                            ('!', 'UNSUBACK'): ['s2']},
        's2_publish': {('?', 'connect'): ['s2_publish'],
                        ('?', 'disconnect'): ['s2_publish'],
                        ('?', 'subscribe'): ['s2_publish'],
                        ('?', 'unsubscribe'): ['s2_publish'],
                        ('?', 'publish'): ['s2_publish'],
                        ('!', 'CONCLOSED'): ['s2'],
                        ('!', 'PUBACK_PUBLISH'): ['s2']}
                
})

def volpato_tretmans_2_iots():
    """The example IOTS used in the paper 'Approximate Active Learning of Nondeterministic Input Output Transition Systems' by Michele Volpato and Jan Tretmans"""
    return Lts.from_state_setup({
        's0': {('?', 'a'): ['s1']},
        's1': {('?', 'a'): ['s2']},
        's2': {('?', 'a'): ['s2'], ('!', 'y'): ['s2'], ('!', 'x'): ['s0']}
    })

def volpato_tretmans_1_iots():
    """The example IOTS used in the paper 'Active Learning of Nondeterministic Systems from an ioco Perspective' by Michele Volpato and Jan Tretmans"""
    return Lts.from_state_setup({
        's0': {('?', 'a'): ['s1', 's2']},
        's1': {('?', 'a'): ['s1'], ('!', 'x'): ['s3']},
        's2': {('?', 'a'): ['s4']},
        's3': {('?', 'a'): ['s3'], ('!', 'x'): ['s5']},
        's4': {('?', 'a'): ['s4'], ('!', 'x'): ['s6']},
        's5': {('?', 'a'): ['s5']},
        's6': {('?', 'a'): ['s6'], ('!', 'y'): ['s5']},
    })
