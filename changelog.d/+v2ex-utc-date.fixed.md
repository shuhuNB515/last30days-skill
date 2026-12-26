V2EX now parses topic `created` timestamps to UTC days (handling timezone offsets and Unix epoch seconds) and returns `None` for invalid date strings instead of slicing the first 10 characters.
