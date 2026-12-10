from tools.config import config
import random


def trim_legacy_bombs(notes, timings):
    colored_times = []
    for idx, row in enumerate(notes):
        for n in range(int(len(row) / 4)):
            if row[n * 4 + 2] in (0, 1):
                colored_times.append(timings[idx])
                break

    if colored_times:
        first_note_time = min(colored_times)
        last_note_time = max(colored_times)
    else:
        first_note_time = None
        last_note_time = None

    trimmed_notes = []
    for idx, row in enumerate(notes):
        keep_bombs = (first_note_time is not None
                      and first_note_time <= timings[idx] <= last_note_time)
        trimmed_row = []
        for n in range(int(len(row) / 4)):
            note = row[n * 4:(n + 1) * 4]
            if note[2] != 3 or keep_bombs:
                trimmed_row.extend(note)
        trimmed_notes.append(trimmed_row)
    return trimmed_notes


def remove_double_notes(notes_all):
    for idx, notes in enumerate(notes_all):
        # each "notes" is one
        type_covered = []
        remove_index = []
        for i in range(int(len(notes) / 4)):
            n_type = notes[i * 4 + 2]
            if n_type == 3:
                # ignore bombs?
                continue
            if n_type not in type_covered:
                type_covered.append(n_type)
            else:
                remove_index.append(i)
        if len(remove_index) > 0:
            remove_index.reverse()
            for r_index in remove_index:
                for _ in range(4):
                    notes.pop(r_index * 4)
            notes_all[idx] = notes

    if config.single_notes_only_strict_flag:
        for idx, notes in enumerate(notes_all):
            if len(notes) > 4:
                target_note = 0 if random.random() > config.single_notes_remove_lr else 1
                for i in range(int(len(notes) / 4)):
                    if notes[i*4+2] == target_note:
                        notes = notes[i*4:i*4+4]
                        break
                # else
                if len(notes) > 4:
                    notes = notes[0:4]
                notes_all[idx] = notes

    return notes_all
