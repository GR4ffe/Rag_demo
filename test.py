import argparse
def main ()->None:
    parser = argparse.ArgumentParser(description="testing")
    parser.add_argument(
        '--meaning',
        type=str,
        default='意义',
        help='尝试'
    )
    

    parser.add_argument(
        '--studentID',
        type=int,
        default=20233802053,
        help='学生ID'
    )
    args = parser.parse_args()
if __name__ == "__main__":
    main()