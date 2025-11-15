"""Profanity detection and filtering utilities for RAG pipeline."""

import re
from typing import List, Set
from langchain_core.pydantic_v1 import BaseModel


class ProfanityFilter:
    """Advanced profanity detection and filtering system."""
    
    def __init__(self):
        self._profanity_words: Set[str] = self._load_profanity_words()
        # Precompile regex patterns for better performance
        self._profanity_regex = re.compile(
            r'\b(' + '|'.join(re.escape(word) for word in self._profanity_words) + r')\b',
            re.IGNORECASE
        )
    
    def _load_profanity_words(self) -> Set[str]:
        """Load comprehensive profanity word list."""
        # Basic profanity words - in production, this would be much more extensive
        # This is a sample list - consider using a more comprehensive list or 
        # a machine learning-based approach for better detection
        profanity_words = {
            # Strong profanity
            'fuck', 'fucking', 'fucker', 'fuckers', 'fucks', 'fucked', 
            'motherfucker', 'motherfuckers', 'motherfucking',
            'shit', 'shitty', 'shittier', 'shittiest', 'shitting', 'shits',
            'cunt', 'cunts', 'cunting',
            'bitch', 'bitches', 'bitchy', 'son of a bitch', 'sonofabitch',
            'asshole', 'assholes', 'asshole', 'dumbass',
            'dick', 'dicks', 'dickhead', 'dickheads', 'penis', 'cock',
            'vagina', 'pussy', 'pussies', 'pussys', 'slut', 'sluts', 'slutty',
            'whore', 'whores', 'whorehouse',
            'bastard', 'bastards', 'basterd',
            
            # Offensive racial/ethnic slurs
            'nigger', 'niggers', 'nigga', 'niggas', 'niglet', 'niglets',
            'chink', 'chinks', 'ching', 'chingchong', 'gook', 'gooks',
            'spic', 'spics', 'wetback', 'wetbacks', 'kike', 'kikes',
            'fag', 'fags', 'faggot', 'faggots', 'faggotty',
            'dyke', 'dykes', 'tranny', 'trannies', 'trans',
            'retard', 'retards', 'retarded', 'mong', 'mongolic',
            
            # Offensive sexual terms
            'blowjob', 'blowjobs', 'fellatio', 'cunnilingus', 'rimjob',
            'handjob', 'handjobs', 'goddamn', 'goddamnit', 'damnit',
            'hell', 'hells', 'bullshit', 'horseshit', 'arse', 'arsehole',
            'bollocks', 'bollock', 'wanker', 'wankers', 'wanking', 'wank',
            'twat', 'twats', 'tosser', 'tossers', 'piss', 'pissed', 'pisser',
            
            # Drug-related profanity
            'weed', 'marijuana', 'pot', 'joint', 'dope', 'heroin', 'cocaine',
            'crack', 'meth', 'methamphetamine', 'ecstasy', 'lsd', 'acid',
            'pcp', 'angel dust', 'shrooms', 'mushrooms',
            
            # Other offensive terms
            'suck', 'sucks', 'sucker', 'suckers', 'damn', 'damned', 'goddamn',
            'crap', 'crappy', 'crappier', 'crappiest', 'fart', 'farts', 'farting',
            'fucker', 'fuckers', 'fucking', 'fucks', 'fucked'
        }
        return profanity_words
    
    def contains_profanity(self, text: str) -> bool:
        """Check if text contains profanity."""
        if not text:
            return False
        return bool(self._profanity_regex.search(text.lower()))
    
    def get_profanity_matches(self, text: str) -> List[str]:
        """Get list of profanity words found in text."""
        if not text:
            return []
        matches = self._profanity_regex.findall(text.lower())
        return list(set(matches))  # Remove duplicates
    
    def filter_text(self, text: str, replacement: str = '[PROFANITY FILTERED]') -> str:
        """Replace profanity in text with replacement."""
        if not text:
            return text
        return self._profanity_regex.sub(replacement, text)
    
    def moderate_content(self, text: str) -> tuple[bool, List[str], str]:
        """
        Moderate content and return (is_safe, profanity_found, filtered_text).
        
        Args:
            text: Text to moderate
            
        Returns:
            Tuple of (is_safe, list_of_profanity_found, filtered_text)
        """
        profanity_found = self.get_profanity_matches(text)
        is_safe = len(profanity_found) == 0
        filtered_text = self.filter_text(text) if not is_safe else text
        
        return is_safe, profanity_found, filtered_text


# Global profanity filter instance
profanity_filter = ProfanityFilter()


def sanitize_input(text: str) -> tuple[bool, List[str], str]:
    """
    Sanitize input text for profanity.
    
    Args:
        text: Input text to check
        
    Returns:
        Tuple of (is_safe, list_of_profanity_found, sanitized_text)
    """
    return profanity_filter.moderate_content(text)


def is_safe_input(text: str) -> bool:
    """
    Check if input text is safe (no profanity).
    
    Args:
        text: Input text to check
        
    Returns:
        True if safe, False if contains profanity
    """
    return profanity_filter.contains_profanity(text) == False