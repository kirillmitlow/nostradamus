import { render, screen } from '@testing-library/react';
import App from './App';

test('renders Nostradamus header', () => {
  render(<App />);
  const headerElement = screen.getByText(/Nostradamus/i);
  expect(headerElement).toBeInTheDocument();
});
